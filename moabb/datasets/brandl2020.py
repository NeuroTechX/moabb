"""Motor Imagery Under Distraction Dataset.

Brandl and Blankertz (2020), Frontiers in Neuroscience.
DOI: 10.3389/fnins.2020.566147
"""

import logging
from pathlib import Path

import mne
import numpy as np
from mne.channels import make_dig_montage, make_standard_montage
from mne.io import RawArray
from pymatreader import read_mat
from requests.exceptions import HTTPError

from . import download as dl
from .base import BaseDataset
from .download import DatasetDownloadError
from .metadata.schema import (
    AcquisitionMetadata,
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


log = logging.getLogger(__name__)

# The Berlin lab's labels for intermediate sites, at the 10-5 electrodes where
# the release's mnt.mat places them. CFC1-CFC8, CCP7 and CCP8 are absent from
# MNE's montages; CCP1-CCP6 exist there but name sites about 2 cm away.
_BERLIN_TO_1005 = {
    "CFC7": "FTT7h",
    "CFC5": "FCC5h",
    "CFC3": "FCC3h",
    "CFC1": "FCC1h",
    "CFC2": "FCC2h",
    "CFC4": "FCC4h",
    "CFC6": "FCC6h",
    "CFC8": "FTT8h",
    "CCP7": "TTP7h",
    "CCP5": "CCP5h",
    "CCP3": "CCP3h",
    "CCP1": "CCP1h",
    "CCP2": "CCP2h",
    "CCP4": "CCP4h",
    "CCP6": "CCP6h",
    "CCP8": "TTP8h",
}


def _montage(ch_names):
    """colin27_1005 positions for ``ch_names``, Berlin labels at their 10-5 sites."""
    std = make_standard_montage("colin27_1005").get_positions()
    ch_pos = {
        ch: std["ch_pos"][site]
        for ch in ch_names
        if (site := _BERLIN_TO_1005.get(ch, ch)) in std["ch_pos"]
    }
    # Keep the fiducials and frame, so set_montage moves every channel into head
    # coordinates exactly as it does with the standard montage.
    return make_dig_montage(
        ch_pos=ch_pos,
        nasion=std["nasion"],
        lpa=std["lpa"],
        rpa=std["rpa"],
        coord_frame=std["coord_frame"],
    )


# DepositOnce bitstream endpoint.
#
# The REST API is on a different host from the web UI. depositonce.tu-berlin.de
# is the Angular front end, and since the DSpace 7 migration it answers *every*
# path -- including ones that used to be files -- with HTTP 200 and the 1306-byte
# app shell rather than a 404. A downloader that only checks the status code
# therefore stores that HTML under the requested .mat name and caches it as a
# successful download. The API host is the one named in the front end's own
# assets/config.json, and it serves the bytes (and honours Range requests).
_BITSTREAM_URL = (
    "https://api-depositonce.tu-berlin.de/server/api/core/bitstreams/{uuid}/content"
)

# The item's stable identifier. The UUIDs below are not stable across a
# re-ingest, so this is what regenerates them:
#
#   curl -sL "https://api-depositonce.tu-berlin.de/server/api/pid/find?id=hdl:11303/10934.2"
#   # -> item uuid; then .../core/items/<uuid>/bundles -> ORIGINAL -> bitstreams
#   #    each carries name, sizeBytes, checkSum and _links.content
_HANDLE = "11303/10934.2"

# Bitstream UUIDs for direct download (resolved from DepositOnce DSpace)
_BITSTREAM_UUIDS = {
    "pp1.mat": "15de7e5f-8e0c-4804-aac4-7452c38baee5",
    "pp2.mat": "95b19d45-dfb0-4cff-890f-454d940667ca",
    "pp3.mat": "33a17a5a-b7f6-4029-a8bb-e755b87d9814",
    "pp4.mat": "6c062ca7-9ea1-4c90-b099-4e02e6a4f2aa",
    "pp5.mat": "05ea8c98-ef3f-4480-8698-4c3717778d8e",
    "pp6.mat": "eda3529d-ed90-44a3-a00a-51a9e2e9ebc7",
    "pp7.mat": "c22c97e4-a64d-4507-b4a4-d4ae5fced559",
    "pp8.mat": "dab37412-2631-43b8-9e1c-98d0ace499bb",
    "pp9.mat": "762a8d35-dcb2-451e-ac69-4a88e583ad62",
    "pp10.mat": "0c2beb44-c5c3-45d8-b3c3-1ba4652b26d3",
    "pp11.mat": "dc4323d1-5192-4b21-b6c8-9332fafbebfa",
    "pp12.mat": "e634f7ff-9531-42c5-924d-064eaeefc6bf",
    "pp13.mat": "33c14c21-2434-40af-ac78-6df7e4cad2f9",
    "pp14.mat": "71edb5a4-4166-426d-b4f3-16de7909ac78",
    "pp15.mat": "ae369c8d-87a5-405e-9636-5038df03d5b8",
    "pp16.mat": "358eef6d-bffe-4562-91fb-0173deafa0ed",
    "mnt.mat": "6bc4de0d-4c65-4bd8-96b2-1f921a800ace",
}

# Every .mat here is a MATLAB v5 or v7.3 file, and both start with the ASCII
# banner "MATLAB". Checking it costs one short read and is what separates a real
# download from an HTML error body saved under a .mat name -- the failure this
# upstream produces silently, because it returns HTTP 200 for missing files.
_MAT_MAGIC = b"MATLAB"


def _download_bitstream(filename, path, force_update, verbose):
    """Download one DepositOnce bitstream and confirm it is really a MAT file."""
    try:
        uuid = _BITSTREAM_UUIDS[filename]
    except KeyError:
        raise ValueError(
            f"No DepositOnce bitstream UUID known for {filename!r}; "
            f"known files: {sorted(_BITSTREAM_UUIDS)}"
        ) from None

    try:
        dest = dl.data_dl(
            _BITSTREAM_URL.format(uuid=uuid),
            "Brandl2020",
            path,
            force_update,
            verbose,
            fname=filename,
        )
    except HTTPError as exc:
        # A UUID that no longer resolves answers 404 with JSON, not 200 with
        # HTML, so the payload check below never sees it. Say what actually has
        # to happen -- the table above is regenerated from the stable handle --
        # instead of surfacing a bare 404 naming an unsearchable UUID.
        raise DatasetDownloadError(
            f"DepositOnce returned {exc} for {filename}. The bitstream UUID "
            f"table in this module may be stale; regenerate it from the stable "
            f"handle {_HANDLE} (see the comment above _BITSTREAM_UUIDS)."
        ) from exc

    with open(dest, "rb") as fid:
        head = fid.read(len(_MAT_MAGIC))
    if head != _MAT_MAGIC:
        # Remove it: a cached bad file is worse than a failed download, because
        # data_dl hashes an existing file against itself to build known_hash, so
        # pooch would report a match and never re-fetch. Only force_update or a
        # manual delete recovers, and nothing would tell the user which.
        Path(dest).unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Downloaded {filename} from DepositOnce is not a MATLAB file "
            f"(starts with {head!r}). The repository answers HTTP 200 with an "
            f"HTML page when it cannot serve a file, so the download looked "
            f"successful. The bad file has been removed. If this persists it is "
            f"not transient -- check whether the item at handle {_HANDLE} is "
            f"still published."
        )
    return dest


# Distraction condition names (runs 2-7 map to conditions 1-6)
_CONDITION_NAMES = {
    1: "clean",
    2: "eyesclosed",
    3: "news",
    4: "numbers",
    5: "flicker",
    6: "stimulation",
}


class Brandl2020(BaseDataset):
    """Motor Imagery under distraction dataset from Brandl and Blankertz 2020.

    Dataset from [1]_.

    This dataset contains 63-channel EEG recordings from 16 healthy subjects
    (6 female, 10 male, age 22-30, mean 26.3) performing left/right hand
    motor imagery under various distraction conditions.

    Each subject completed 1 session with 7 runs:

    - **Run 0 (calibration):** 72 trials, no feedback, no distraction
    - **Runs 1-6 (feedback):** 72 trials each with auditory feedback,
      under 6 distraction conditions (clean, eyes closed, news, numbers,
      flicker, vibro-tactile stimulation)

    Total: 504 trials per subject (252 left, 252 right).

    Auditory cues ("links"/"rechts") indicated left/right hand imagery.
    Trial duration was 4.5 s with 2.5 s inter-trial interval. EEG was
    recorded at 1000 Hz using 63 wet Ag/AgCl electrodes (Fast'n Easy Cap)
    with nose reference and two BrainAmp amplifiers (Brain Products).

    Event codes encode both the distraction condition and the motor imagery
    class: condition * 10 + class, where class 1 = left_hand and
    class 2 = right_hand. For the calibration run, codes are 11 (left)
    and 12 (right). For feedback runs, codes are condition * 10 + class
    (e.g., 21/22 for eyes closed, 31/32 for news, etc.).

    For MOABB, all codes ending in 1 are mapped to ``left_hand`` and
    all codes ending in 2 are mapped to ``right_hand``.

    Parameters
    ----------
    subjects : list of int | None
        List of subject IDs to select, or None for all 16 subjects.
    sessions : list of str | None
        List of session names to select, or None for all sessions.
    split_by_condition : bool, default=True
        If ``True`` (default), split the continuous feedback recording into six
        per-condition runs (``"1clean"`` through ``"6stimulation"``). If
        ``False``, keep the feedback recording as a single continuous run
        (``"1feedback"``) so interleaved distraction blocks remain in their
        true chronological acquisition order without duplicating the recording
        across conditions.
    return_all_modalities : bool, default=False
        If ``True``, return all available modalities instead of EEG only.

    .. note::

       The data files are MATLAB v7.3 (HDF5) format, approximately
       600-770 MB each (total ~10.7 GB for all 16 subjects). The first
       download may take considerable time.

    References
    ----------
    .. [1] Brandl, S. and Blankertz, B. (2020). Motor Imagery Under
           Distraction -- An Open Access BCI Dataset. Frontiers in
           Neuroscience, 14, 566147.
           https://doi.org/10.3389/fnins.2020.566147

    Notes
    -----
    .. versionadded:: 1.2.0
    """

    nemar_id = "nm000329"
    nemar_seed_cache = True
    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=1000.0,
            channel_types={"eeg": 63},
            hardware="2x BrainAmp (Brain Products)",
            reference="nose",
            sensors=[
                "AF3",
                "AF4",
                "C1",
                "C2",
                "C3",
                "C4",
                "C5",
                "C6",
                "CCP1",
                "CCP2",
                "CCP3",
                "CCP4",
                "CCP5",
                "CCP6",
                "CCP7",
                "CCP8",
                "CFC1",
                "CFC2",
                "CFC3",
                "CFC4",
                "CFC5",
                "CFC6",
                "CFC7",
                "CFC8",
                "CP1",
                "CP2",
                "CP3",
                "CP4",
                "CP5",
                "CP6",
                "CPz",
                "Cz",
                "F1",
                "F10",
                "F2",
                "F3",
                "F4",
                "F5",
                "F6",
                "F9",
                "FC1",
                "FC2",
                "FC3",
                "FC4",
                "FC5",
                "FC6",
                "FCz",
                "Fp1",
                "Fp2",
                "Fz",
                "O1",
                "O2",
                "P1",
                "P2",
                "P3",
                "P4",
                "P5",
                "P6",
                "PO3",
                "PO4",
                "Pz",
                "T7",
                "T8",
            ],
            line_freq=50.0,
            montage="standard_1005",
            sensor_type="Ag/AgCl wet",
            cap_manufacturer="EasyCap",
            cap_model="Fast'n Easy Cap",
            software="BBCI Toolbox (MATLAB)",
        ),
        participants=ParticipantMetadata(
            n_subjects=16,
            gender={"female": 6, "male": 10},
            age_mean=26.3,
            health_status="healthy",
            species="homo sapiens",
            bci_experience="mostly naive (3/16 had prior BCI experience)",
        ),
        experiment=ExperimentMetadata(
            paradigm="imagery",
            n_classes=2,
            class_labels=["left_hand", "right_hand"],
            events={"left_hand": 1, "right_hand": 2},
            trial_duration=4.5,
            study_design=(
                "Motor imagery under distraction: 1 calibration run (no feedback, "
                "no distraction) + 6 feedback runs with different distraction "
                "conditions (clean, eyes closed, news, number search, flicker, "
                "vibro-tactile stimulation)"
            ),
            stimulus_type="auditory",
            stimulus_modalities=["auditory"],
            primary_modality="auditory",
            mode="online",
            synchronicity="cue-based",
            feedback_type="auditory",
            has_training_test_split=False,
            instructions=(
                "Subjects received auditory cues ('links' for left, 'rechts' for "
                "right) and performed motor imagery of left or right hand movement"
            ),
            tasks=[
                "calibration",
                "clean",
                "eyesclosed",
                "news",
                "numbers",
                "flicker",
                "stimulation",
            ],
        ),
        documentation=DocumentationMetadata(
            doi="10.3389/fnins.2020.566147",
            publication_year=2020,
            investigators=["Stephanie Brandl", "Benjamin Blankertz", "Tobias Dahne"],
            senior_author="Benjamin Blankertz",
            institution="Technische Universitaet Berlin",
            institution_department="Department of Neurotechnology",
            country="DE",
            data_url="https://depositonce.tu-berlin.de/handle/11303/10934.2",
            license="CC-BY-NC-ND-4.0",
            repository="DepositOnce TU Berlin",
            ethics_approval=[
                "Approved by the ethics committee of the Charite University "
                "Medicine Berlin"
            ],
            keywords=[
                "brain-computer interface",
                "motor imagery",
                "EEG",
                "distraction",
                "open access",
                "BCI",
            ],
            funding=["BMBF/BIFOLD (01IS18025A, 01IS18037A)"],
            how_to_acknowledge=(
                "Please cite: Brandl, S. and Blankertz, B. (2020). Motor Imagery "
                "Under Distraction -- An Open Access BCI Dataset. Frontiers in "
                "Neuroscience, 14, 566147. https://doi.org/10.3389/fnins.2020.566147"
            ),
        ),
        sessions_per_subject=1,
        runs_per_session=7,
        tags=Tags(pathology=["Healthy"], modality=["Motor"], type=["Motor Imagery"]),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["CSP+LDA"],
            feature_extraction=["CSP", "bandpower"],
            frequency_bands={"mu": [8.0, 13.0], "beta": [13.0, 30.0]},
            spatial_filters=["CSP"],
        ),
        cross_validation=CrossValidationMetadata(
            cv_method="holdout", evaluation_type=["within_subject"]
        ),
        bci_application=BCIApplicationMetadata(
            applications=["motor_control"], environment="laboratory", online_feedback=True
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="motor_imagery",
            imagery_tasks=["left_hand", "right_hand"],
            cue_duration_s=None,
            imagery_duration_s=4.5,
        ),
        data_structure=DataStructureMetadata(
            n_trials=504,
            n_trials_per_class={"left_hand": 252, "right_hand": 252},
            n_blocks=7,
            trials_context=(
                "7 runs per subject: 1 calibration (72 trials) + 6 feedback "
                "runs (72 trials each, 6 distraction conditions)"
            ),
        ),
        data_processed=False,
        file_format="MAT (HDF5 v7.3)",
        abstract=(
            "We present an open-access dataset of a motor imagery "
            "brain-computer interface (BCI) experiment conducted under "
            "six different distraction conditions. Sixteen healthy participants "
            "performed left vs. right hand motor imagery while being "
            "distracted by flickering video, number search tasks, news "
            "listening, eyes closed, vibro-tactile stimulation, or no "
            "distraction. Each participant completed one calibration run "
            "without feedback and six feedback runs under the different "
            "distraction conditions, resulting in 504 trials per subject."
        ),
        methodology=(
            "Participants completed one session with 7 runs of 72 trials each. "
            "Run 1 was calibration (no feedback, no distraction). Runs 2-7 "
            "included auditory feedback and one of six distraction conditions. "
            "Auditory cues indicated left or right hand imagery. Trial "
            "duration was 4.5 s with 2.5 s ITI. Online classification used "
            "CSP with LDA. EEG recorded at 1000 Hz with 63 channels, nose "
            "reference, using two BrainAmp amplifiers."
        ),
    )

    def __init__(
        self,
        subjects=None,
        sessions=None,
        *,
        split_by_condition=True,
        return_all_modalities=False,
    ):
        self.split_by_condition = bool(split_by_condition)
        super().__init__(
            subjects=list(range(1, 17)),
            sessions_per_subject=1,
            events={"left_hand": 1, "right_hand": 2},
            code="Brandl2020",
            interval=[0, 4.5],
            paradigm="imagery",
            doi="10.3389/fnins.2020.566147",
            selected_subjects=subjects,
            selected_sessions=sessions,
            return_all_modalities=return_all_modalities,
        )

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise ValueError(
                f"Invalid subject number {subject}, must be in {self.subject_list}"
            )

        return [
            # Subject data, then the montage that is shared across subjects.
            _download_bitstream(f"pp{subject}.mat", path, force_update, verbose),
            _download_bitstream("mnt.mat", path, force_update, verbose),
        ]

    def _get_single_subject_data(self, subject):
        """Return data for a single subject.

        Returns
        -------
        dict
            ``{"0": {"0calibration": raw, "1clean": raw, "2eyesclosed": raw,
            "3news": raw, "4numbers": raw, "5flicker": raw,
            "6stimulation": raw}}``
        """
        file_paths = self.data_path(subject)
        subj_path = file_paths[0]

        mat = read_mat(subj_path)

        # cnt_orig is a 1x2 cell array (calibration, feedback).
        # pymatreader resolves it to a list of dicts.
        cnt_orig = mat["cnt_orig"]
        mrk_orig = mat["mrk_orig"]

        # Extract channel names and sfreq from first entry
        cnt0 = cnt_orig[0]
        ch_names = cnt0["clab"]
        if isinstance(ch_names, str):
            ch_names = [ch_names]
        sfreq = float(np.asarray(cnt0["fs"]).flat[0])

        # Standardize channel names for MNE compatibility
        ch_names = [ch.replace("Z", "z").replace("FP", "Fp") for ch in ch_names]

        runs = {}

        # --- Process calibration data (cnt_orig[0]) ---
        calib_raw = self._process_segment(cnt_orig[0], mrk_orig[0], ch_names, sfreq)
        runs["0calibration"] = calib_raw

        # --- Process feedback data (cnt_orig[1]) ---
        # The feedback data is one continuous recording with interleaved
        # distraction blocks; split by condition unless chronological order is
        # requested via split_by_condition=False.
        feedback_raw = self._process_segment(
            cnt_orig[1],
            mrk_orig[1],
            ch_names,
            sfreq,
            split_by_condition=self.split_by_condition,
        )
        if isinstance(feedback_raw, dict):
            runs.update(feedback_raw)
        else:
            runs["1feedback"] = feedback_raw

        return {"0": runs}

    def _process_segment(self, cnt, mrk, ch_names, sfreq, split_by_condition=False):
        """Process one segment (calibration or feedback) of the data.

        Parameters
        ----------
        cnt : dict
            The cnt_orig entry (pymatreader dict with keys 'x', 'clab', 'fs').
        mrk : dict
            The mrk_orig entry (pymatreader dict with keys 'time', 'event').
        ch_names : list of str
            Channel names.
        sfreq : float
            Sampling frequency.
        split_by_condition : bool
            If True, split feedback data into separate runs by condition.

        Returns
        -------
        raw or dict of raw
            If split_by_condition is False, returns a single Raw object.
            If True, returns a dict of {run_name: Raw} for each condition.
        """
        # Data: ensure shape is [n_channels, n_samples].
        # pymatreader returns MATLAB's [n_samples, n_channels] convention.
        raw_data = np.asarray(cnt["x"])
        n_ch = len(ch_names)
        if raw_data.shape[0] == n_ch:
            data = raw_data  # already [n_channels, n_samples]
        else:
            data = raw_data.T  # transpose to [n_channels, n_samples]

        # Marker times (in ms) and event descriptions
        mrk_time = np.asarray(mrk["time"]).flatten()
        desc = np.asarray(mrk["event"]["desc"]).flatten().astype(int)

        # Convert marker times from ms to samples
        mrk_samples = np.round(mrk_time / 1000.0 * sfreq).astype(int)

        if not split_by_condition:
            # Simple case: create one Raw with all data
            return self._make_raw(data, ch_names, sfreq, mrk_samples, desc)
        else:
            # Split feedback data into runs by distraction condition
            # Condition codes: 1x=clean, 2x=eyes_closed, 3x=news,
            # 4x=numbers, 5x=flicker, 6x=stimulation
            # where x=1 is left, x=2 is right

            conditions = desc // 10  # Extract condition number
            unique_conditions = np.unique(conditions)

            runs = {}
            for cond_num in sorted(unique_conditions):
                if cond_num < 1 or cond_num > 6:
                    continue

                cond_mask = conditions == cond_num
                cond_samples = mrk_samples[cond_mask]
                cond_desc = desc[cond_mask]

                # Find data boundaries for this condition
                # Include some buffer before first marker and after last marker
                buffer_before = int(1.0 * sfreq)  # 1 s before first trial
                buffer_after = int(6.0 * sfreq)  # 6 s after last trial

                start_sample = max(0, cond_samples[0] - buffer_before)
                end_sample = min(data.shape[1], cond_samples[-1] + buffer_after)

                # Extract data segment for this condition
                seg_data = data[:, start_sample:end_sample].copy()

                # Adjust marker samples to be relative to segment start
                seg_samples = cond_samples - start_sample

                cond_name = _CONDITION_NAMES.get(cond_num, f"cond{cond_num}")
                run_name = f"{cond_num}{cond_name}"

                runs[run_name] = self._make_raw(
                    seg_data, ch_names, sfreq, seg_samples, cond_desc
                )

            return runs

    def _make_raw(self, data, ch_names, sfreq, marker_samples, marker_desc):
        """Create an MNE Raw object from continuous data and markers.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            EEG data in microvolts.
        ch_names : list of str
            Channel names.
        sfreq : float
            Sampling frequency.
        marker_samples : ndarray
            Sample indices of event markers.
        marker_desc : ndarray
            Event descriptions/trigger codes.

        Returns
        -------
        raw : mne.io.RawArray
            MNE Raw object with events as annotations.
        """
        n_channels = data.shape[0]

        # Scale from microvolts to volts
        data_volts = data.astype(np.float64) * 1e-6

        # Build stim channel
        stim = np.zeros((1, data_volts.shape[1]))
        for samp, code in zip(marker_samples, marker_desc):
            if 0 <= samp < stim.shape[1]:
                # Map event codes: codes ending in 1 -> left_hand (1),
                # codes ending in 2 -> right_hand (2)
                class_code = code % 10
                if class_code in (1, 2):
                    stim[0, samp] = class_code

        # Combine EEG and stim channels
        full_data = np.vstack([data_volts, stim])

        ch_names_full = list(ch_names) + ["STI"]
        ch_types = ["eeg"] * n_channels + ["stim"]
        info = mne.create_info(ch_names_full, sfreq, ch_types)
        raw = RawArray(data=full_data, info=info, verbose=False)
        raw.set_montage(_montage(ch_names), on_missing="warn")
        return raw
