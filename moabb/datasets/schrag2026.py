"""Pediatric SSVEP-based BCI dataset (Schrag et al. 2026).

Preprint DOI: 10.21203/rs.3.rs-9347306/v1
Data DOI:     10.5281/zenodo.20848097
"""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
import zipfile
from pathlib import Path
from tempfile import mkdtemp

import mne
import numpy as np

from . import download as dl
from ._xdf import read_xdf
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
    PreprocessingMetadata,
    SignalProcessingMetadata,
    Tags,
)
from .utils import safe_extract_zip


log = logging.getLogger(__name__)

_SIGN = "Schrag2026"
# Version 3.0 ships one archive per subject (~20-40 MB) instead of the single
# ~1.2 GB DatasetData.zip of version 1.0, so only the requested subject is
# fetched. It is also the version the authors relicensed to CC-BY-4.0.
_ZENODO_URL = "https://zenodo.org/api/records/20848097/files/P{subject:03d}.zip/content"
_DOI = "10.5281/zenodo.20848097"
_PREPRINT_DOI = "10.21203/rs.3.rs-9347306/v1"

# 16 channels in the order recorded by g.USBamp (Schrag 2026, sec. EEG Acquisition).
_CH_NAMES = [
    "Fz",
    "F4",
    "F8",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "P4",
    "P8",
    "PO7",
    "PO8",
    "O1",
    "Oz",
    "O2",
]
_SFREQ = 256.0
_N_SUBJECTS = 47
_TRIAL_DURATION_S = 5.0

# 4-target SSVEP game frequencies, as strings (MOABB uses the keys as event names).
_GAME_EVENTS = {"6.25": 1, "10": 2, "11.11": 3, "14.28": 4}
_PERSONALIZATION_FREQ = "10"  # all 12 personalization stimuli flicker at 10 Hz
_PERSONALIZATION_LABELS = [
    f"Contrast{c}Size{s}" for c in range(1, 5) for s in range(1, 4)
]

# Run keys must start with an integer (BaseDataset.check_run_names).
_R_STD, _R_PERS, _R_PERSO = "0standard", "1personal", "2personalization"
_DRIFT_EMPTY_GAME_SUBJECTS = frozenset({16, 23, 26, 39, 43, 46})

# Game XDF filename: sub-P###_ses-S001_task-T{2,3}_acq-{BW|CXSX}_M{1,2}_run-...
_GAME_FILE_RE = re.compile(r"sub-P(\d+)_ses-S\d+_task-T[23]_acq-(BW|C\dS\d)_M([12])_run-")

# Per-subject demographics (47 rows from Participant_Demographic_Info.csv).
# fmt: off
_AGES = [12, 10, 12, 13, 16, 14,  9, 17, 16,  8, 11,  9, 10, 17, 17,  6,
         16, 17, 15, 10, 12,  8, 11, 17, 17, 17,  9, 17, 17, 17, 17, 18,
         10, 12, 11,  9, 17, 14,  5, 15, 15, 16,  5,  8,  6,  7, 10]
_M, _F = "male", "female"
_SEXES = [_M, _F, _F, _M, _M, _M, _M, _M, _M, _F, _M, _M, _M, _F, _F, _F,
          _F, _F, _M, _F, _M, _M, _M, _M, _F, _F, _M, _F, _F, _F, _F, _F,
          _M, _M, _M, _M, _M, _M, _M, _M, _M, _F, _M, _F, _M, _F, _M]
# fmt: on


class Schrag2026Pediatric(BaseDataset):
    """SSVEP-based BCI dataset in children and adolescents (Schrag et al. 2026).

    Dataset from [1]_, hosted on Zenodo [2]_.

    Forty-seven neurotypical children and adolescents (ages 5-18, mean
    12.6 +/- 3.9 yr; 40.4% female) recorded with a g.tec g.GAMMAsys gel-based
    system (16 scalp channels at 256 Hz, ground Fpz, earlobe reference)
    completed a two-stage SSVEP-BCI session: (a) a *personalization
    pipeline* presenting 12 visual stimuli (4 contrasts x 3 sizes) all
    flickering at 10 Hz, and (b) an *online 4-target SSVEP game* at
    6.25 / 10 / 11.11 / 14.28 Hz, played twice (once with the personal
    stimulus, once with a high-contrast standard) across two themed maps.

    By default this class exposes the SSVEP game runs only -- a single
    session per subject holding two runs (``"0standard"``, ``"1personal"``),
    5 s trials at four target frequencies. Set
    ``include_personalization=True`` to also load the 12-stimulus
    personalization recording as a third run ``"2personalization"``; all
    its trials carry the ``"10"`` event since every personalization
    stimulus flickers at 10 Hz, conflating with the game's 10 Hz target if
    both are loaded.

    .. warning::
        Trial labels for the game runs come from the recorded fbCCA
        classifier output (the ``Selected SPO`` column of the per-game
        movement CSV) -- the frequency *the system identified* during the
        live game, which then drove avatar movement. They are **not**
        ground-truth target frequencies; treating ``y`` as such biases
        benchmarks toward fbCCA's behaviour. For ground-truth labels parse
        ``Intended Movement Direction`` together with the per-trial
        corner-to-frequency mapping (randomised across the game; not
        currently exposed by this loader).

    .. warning::
        A game run whose ``Trial Started`` marker count drifts more than
        10%% from its movements-CSV row count has all its labels dropped
        (see :func:`_load_game_run`); that run is then **skipped** rather
        than returned, with a logged warning naming the subject and run.
        At least one subject (subject 1, personal-stimulus run) is known
        to hit this on the released archive. A subject whose every game
        run drifts this way yields zero runs; ``_get_single_subject_data``
        then raises ``FileNotFoundError`` instead of writing an
        unannotated ``Raw`` (BIDS requires every ``Raw`` to carry
        annotations).

    .. note::
        Zenodo publishes one archive per subject, so loading a subject
        downloads only that subject (~20-40 MB).
        (``pip install moabb[xdf]``).

    References
    ----------
    .. [1] E. Schrag, D. Comaduran Marquez, A. Kirton, and E. Kinney-Lang,
       "A steady-state visual evoked potential-based brain-computer
       interface dataset in children and adolescents," Research Square
       preprint, 2026. DOI: 10.21203/rs.3.rs-9347306/v1
    .. [2] Schrag et al., 2026 SSVEP Pediatric Dataset.
       Zenodo. DOI: 10.5281/zenodo.20848097 (v3.0; v1.0: 10.5281/zenodo.19440997)
    """

    nemar_id = "nm000334"
    nemar_seed_cache = True
    nemar_use_bids = True

    METADATA = DatasetMetadata(
        acquisition=AcquisitionMetadata(
            sampling_rate=_SFREQ,
            channel_types={"eeg": 16},
            montage="standard_1005",
            hardware="g.tec g.GAMMAsys + g.USBamp + g.GAMMAcap",
            sensors=list(_CH_NAMES),
            reference="earlobe",
            ground="Fpz",
            line_freq=60.0,
            sensor_type="active",
            electrode_type="wet",
            electrode_material="Ag/AgCl gel",
            cap_manufacturer="g.tec",
            software="Unity3D + BCI-Essentials + Lab Streaming Layer (LSL)",
        ),
        participants=ParticipantMetadata(
            n_subjects=_N_SUBJECTS,
            health_status="healthy",
            gender={"female": 19, "male": 28},
            age_mean=12.6,
            age_std=3.9,
            age_min=5,
            age_max=18,
            ages=list(_AGES),
            sexes=list(_SEXES),
            bci_experience="naive",
            species="human",
        ),
        experiment=ExperimentMetadata(
            paradigm="ssvep",
            events=dict(_GAME_EVENTS),
            n_classes=4,
            class_labels=list(_GAME_EVENTS),
            trial_duration=_TRIAL_DURATION_S,
            stimulus_type="flickering visual targets (4-target game)",
            stimulus_modalities=["visual"],
            primary_modality="visual",
            synchronicity="synchronous",
            mode="online",
            task_type="SSVEP-controlled videogame (4-target navigation)",
            feedback_type="visual",
            study_design=(
                "Per-subject pipeline: (1) personalization (12 stimuli at "
                "10 Hz, 5 s on / 5 s baseline / pairwise comfort, ~20 sets), "
                "(2) online 4-target SSVEP game played twice -- personal "
                "stimulus and standard high-contrast stimulus across two "
                "themed maps."
            ),
        ),
        documentation=DocumentationMetadata(
            funding=[
                "Alberta Innovates",
                "Cumming School of Medicine",
                "Alberta Children's Hospital Foundation (No. 10026817)",
            ],
            doi=_PREPRINT_DOI,
            associated_paper_doi=_PREPRINT_DOI,
            related_paper_dois=[_DOI, "10.5281/zenodo.19440997"],
            data_url=f"https://doi.org/{_DOI}",
            investigators=[
                "Emily Schrag",
                "Daniel Comaduran Marquez",
                "Adam Kirton",
                "Eli Kinney-Lang",
            ],
            senior_author="Eli Kinney-Lang",
            institution="University of Calgary",
            country="CA",
            repository="Zenodo",
            # Versions 1.0 and 2 registered cc-by-nd-4.0 while the preprint
            # said CC-BY-4.0; the authors resolved that in version 3.0, whose
            # Zenodo record registers cc-by-4.0. (The dataset_description.json
            # inside the v3.0 archive still carries the superseded ND string;
            # the Zenodo record is authoritative.)
            license="CC-BY-4.0",
            publication_year=2026,
            ethics_approval=[
                "University of Calgary Conjoint Health Research Ethics Board (REB25-0723)"
            ],
            keywords=[
                "SSVEP",
                "BCI",
                "pediatric",
                "children",
                "adolescents",
                "stimulus personalization",
                "comfort",
                "EEG",
            ],
            description=(
                "Open-access pediatric SSVEP-BCI dataset: 47 "
                "children aged 5-18 performing a personalization "
                "pipeline and an online 4-target SSVEP game with "
                "both personal and standard stimuli."
            ),
        ),
        preprocessing=PreprocessingMetadata(
            data_state="raw", preprocessing_applied=False
        ),
        paradigm_specific=ParadigmSpecificMetadata(
            detected_paradigm="ssvep", stimulus_frequencies_hz=[6.25, 10.0, 11.11, 14.28]
        ),
        data_structure=DataStructureMetadata(
            n_trials=12,
            trials_context=(
                "Each game session contains ~30-160 movement trials (one "
                "per 5 s SSVEP stimulation period). Of these, exactly 12 "
                "are ground-truth target events (4 frequencies x 3 "
                "predefined target positions, minus skipped events on "
                "certain map layouts; see Notes.pdf in the Zenodo "
                "deposit). The remaining trials are user-driven movements "
                "whose labels are fbCCA classifier outputs, not ground "
                "truth -- this loader exposes all classifier-labelled "
                "trials with non-empty Selected SPO."
            ),
        ),
        signal_processing=SignalProcessingMetadata(
            classifiers=["fbCCA"],
            feature_extraction=["fbCCA"],
            frequency_bands={"analysis": [3.0, 29.0]},
        ),
        bci_application=BCIApplicationMetadata(
            environment="lab", online_feedback=True, applications=["navigation game"]
        ),
        tags=Tags(pathology=["healthy"], modality=["visual"], type=["perception"]),
        sessions_per_subject=1,
        runs_per_session=2,
        file_format="XDF",
    )

    def __init__(self, subjects=None, sessions=None, *, include_personalization=False):
        self.include_personalization = bool(include_personalization)
        self.nemar_bids_filters = (
            None
            if self.include_personalization
            else {"acquisition": ["standard", "personal"]}
        )
        super().__init__(
            subjects=list(range(1, _N_SUBJECTS + 1)),
            sessions_per_subject=1,
            events=dict(_GAME_EVENTS),
            code="Schrag2026Pediatric",
            interval=[0.0, _TRIAL_DURATION_S],
            paradigm="ssvep",
            doi=_PREPRINT_DOI,
            selected_subjects=subjects,
            selected_sessions=sessions,
        )

    # ----- Subject loading ----------------------------------------------

    def _get_single_subject_data_from_nemar(self, subject, path=None):
        if not self.include_personalization and subject in _DRIFT_EMPTY_GAME_SUBJECTS:
            raise FileNotFoundError(
                f"Subject {subject} has zero labelled game runs after >10% drift filtering."
            )
        return super()._get_single_subject_data_from_nemar(subject, path=path)

    def _get_single_subject_data(self, subject):
        eeg_dir = Path(self.data_path(subject)) / "EEG"
        if not eeg_dir.is_dir():
            raise FileNotFoundError(f"EEG dir missing for subject {subject}: {eeg_dir}")

        # One visit per subject = one session; the game is played twice (standard
        # and personal stimulus) so those are two runs, matched by acq tag.
        runs = {}
        for path in eeg_dir.glob(f"sub-P{subject:03d}_*task-T[23]*.xdf"):
            m = _GAME_FILE_RE.match(path.stem)
            if m is None:
                continue
            key = _R_STD if m.group(2) == "BW" else _R_PERS
            raw = _load_game_run(path)
            if len(raw.annotations) == 0:
                # The >10% Trial/CSV drift policy in _load_game_run already
                # dropped every label for this run (logged there as an
                # [ERROR]); a zero-annotation Raw cannot be written to BIDS
                # (bids_interface._write_file requires annotations), so skip
                # the run entirely rather than return unusable data.
                log.warning(
                    "Subject %d: run %r (%s) has zero labelled trials after "
                    "the >10%% drift policy dropped all labels; skipping "
                    "this run instead of returning an unannotated Raw.",
                    subject,
                    key,
                    path.name,
                )
                continue
            runs[key] = raw

        # Personalization (T1) is a single XDF per subject, opt-in, third run.
        if self.include_personalization:
            t1_path = next(eeg_dir.glob(f"sub-P{subject:03d}_*task-T1*_eeg.xdf"), None)
            if t1_path is None:
                log.warning(
                    "Subject %d: personalization (T1) XDF missing in %s", subject, eeg_dir
                )
            else:
                runs[_R_PERSO] = _load_personalization_run(t1_path)

        if not runs:
            raise FileNotFoundError(f"No XDF files matched expected pattern in {eeg_dir}")
        return {"0": runs}

    # ----- Download / extract -------------------------------------------

    def data_path(
        self, subject, path=None, force_update=False, update_path=None, verbose=None
    ):
        if subject not in self.subject_list:
            raise ValueError(f"Invalid subject number: {subject}")

        from filelock import FileLock

        root = Path(dl.get_dataset_path(_SIGN, path)) / f"MNE-{_SIGN.lower()}-data"
        root.mkdir(parents=True, exist_ok=True)
        subject_dir = root / f"P{subject:03d}"
        # A populated, read-only data mount cannot create a lock or change files.
        if not force_update and not os.access(root, os.W_OK) and _has_eeg(subject_dir):
            return str(subject_dir)
        # Lock the cache check and download too: force_update replaces the ZIP.
        with FileLock(root / f"P{subject:03d}.lock"):
            if not force_update and _has_eeg(subject_dir):
                return str(subject_dir)

            zip_path = Path(
                dl.data_dl(
                    _ZENODO_URL.format(subject=subject),
                    _SIGN,
                    path,
                    force_update,
                    verbose,
                    fname=f"P{subject:03d}.zip",
                )
            )
            staging = Path(mkdtemp(dir=root, prefix=f".P{subject:03d}-"))
            previous = staging / "previous"
            keep_previous = True
            try:
                staged_subject = staging / subject_dir.name
                with zipfile.ZipFile(zip_path) as zf:
                    prefix = f"P{subject:03d}/"
                    members = [i for i in zf.infolist() if i.filename.startswith(prefix)]
                    if not members:
                        raise FileNotFoundError(
                            f"No entries under {prefix!r} in {zip_path.name}"
                        )
                    safe_extract_zip(zf, staging, members=members)
                if not _has_eeg(staged_subject):
                    raise FileNotFoundError(f"EEG recording missing in {zip_path.name}")

                if os.path.lexists(subject_dir):
                    _keep_local_files(subject_dir, staged_subject)
                    os.replace(subject_dir, previous)
                try:
                    os.replace(staged_subject, subject_dir)
                except BaseException:
                    if os.path.lexists(previous):
                        os.replace(previous, subject_dir)
                    raise
                # An automatic repair may replace a locally edited archive member.
                keep_previous = not force_update
            finally:
                if keep_previous and os.path.lexists(previous):
                    log.warning("Previous subject data retained at %s", previous)
                else:
                    shutil.rmtree(staging)
        return str(subject_dir)


# ----- Helpers (module level so they're easy to read top-to-bottom) -----


def _has_eeg(subject_dir):
    if not any(
        p.is_file() and p.stat().st_size for p in (subject_dir / "EEG").glob("*.xdf")
    ):
        return False
    try:
        with zipfile.ZipFile(subject_dir.with_suffix(".zip")) as archive:
            members = archive.infolist()
    except (FileNotFoundError, PermissionError, zipfile.BadZipFile):
        return True  # A seeded recording can be used without a readable ZIP.

    # An interrupted legacy extraction can contain a whole XDF but no movement labels.
    sizes = {
        path.relative_to(subject_dir.parent).as_posix(): path.stat().st_size
        for path in subject_dir.rglob("*")
        if path.is_file()
    }
    prefix = subject_dir.name + "/"
    return all(
        sizes.get(item.filename) == item.file_size
        for item in members
        if item.filename.startswith(prefix) and not item.is_dir()
    )


def _keep_local_files(previous, current):
    """Carry extra files into a refresh without copying or modifying replaced recordings."""
    for source in previous.iterdir():
        target = current / source.name
        source_is_dir = source.is_dir()
        directory = source_is_dir and not source.is_symlink()
        if target.exists():
            if source_is_dir != target.is_dir():
                raise FileExistsError(
                    f"File and directory conflict during refresh: {source}"
                )
            if directory:
                _keep_local_files(source, target)
        elif directory:
            shutil.copytree(source, target, symlinks=True)
        else:
            shutil.copy2(source, target, follow_symlinks=False)


def _load_xdf_streams(fpath):
    """Return ``(eeg_stream, marker_stream)`` from an XDF.

    The marker stream is picked by name: each recording also ships an
    empty ``gUSBamp-1Markers`` stream that wins a type-based ``"Markers"``
    match in some files (it appears first in the XDF stream order).
    """
    streams, _ = read_xdf(str(fpath))
    eeg_stream = marker_stream = None
    for s in streams:
        if s["info"]["type"][0] == "EEG":
            eeg_stream = s
        if s["info"]["name"][0] == "UnityMarkerStream":
            marker_stream = s
    if eeg_stream is None or marker_stream is None:
        raise RuntimeError(f"Missing EEG or UnityMarkerStream in {fpath.name}")
    return eeg_stream, marker_stream


def _read_unity_markers(marker_stream):
    """Return ``(marker_ts, markers)`` arrays from a UnityMarkerStream payload."""
    marker_ts = np.asarray(marker_stream["time_stamps"], dtype=float)
    markers = [str(p[0]) if p else "" for p in marker_stream["time_series"]]
    return marker_ts, markers


def _build_raw(eeg_stream, annotations):
    """Build an :class:`mne.io.RawArray` from an XDF EEG stream + annotations.

    Reorders the XDF channels to match :data:`_CH_NAMES`, scales microvolts
    to volts, sets the standard 10-20 montage, and shifts annotation onsets
    so they are relative to the recording start (XDF stamps are absolute LSL
    seconds; MNE wants offsets from t0).
    """
    chans = eeg_stream["info"]["desc"][0]["channels"][0]["channel"]
    labels = [c["label"][0] for c in chans]
    try:
        idx = [labels.index(name) for name in _CH_NAMES]
    except ValueError as exc:
        raise RuntimeError(f"Channel not found in XDF stream (have: {labels})") from exc

    # gUSBamp samples are stored in microvolts; MNE expects volts.
    data = np.asarray(eeg_stream["time_series"]).T[idx, :] * 1e-6
    info = mne.create_info(_CH_NAMES, _SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(
        mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore"
    )

    if len(annotations):
        t0 = float(eeg_stream["time_stamps"][0])
        raw.set_annotations(
            mne.Annotations(
                onset=np.asarray(annotations.onset) - t0,
                duration=annotations.duration,
                description=annotations.description,
            )
        )
    return raw


def _load_game_run(fpath):
    """SSVEP-game XDF -> Raw with one annotation per labelled trial.

    Trial onsets come from ``"Trial Started"`` Unity markers; labels come
    from the matching ``movements_*.csv``'s ``Selected SPO`` column (the
    live fbCCA classifier output that drove the avatar). Trials with empty
    SPO (blocked moves) are dropped.

    Trials are paired with CSV rows by index. Some sessions have a few
    extra trailing CSV rows from end-of-game bookkeeping; if the count
    drift is large (>10 percent) we drop the run's labels entirely rather
    than emit silently-shifted ones. The caller (``_get_single_subject_data``)
    then skips the resulting zero-annotation run instead of returning it, so
    a high-drift run never reaches the BIDS writer unannotated.
    """
    eeg_stream, marker_stream = _load_xdf_streams(fpath)
    marker_ts, markers = _read_unity_markers(marker_stream)
    trial_starts = [i for i, m in enumerate(markers) if m == "Trial Started"]

    # Find the sibling movements CSV using the EEG filename.
    m = _GAME_FILE_RE.match(fpath.stem)
    csv_path = (
        (
            fpath.parent.parent
            / "Movements"
            / f"movements_P{m.group(1)}_{m.group(2)}_M{m.group(3)}.csv"
        )
        if m
        else None
    )

    spos = []
    if csv_path is None or not csv_path.is_file():
        log.warning("No movement CSV alongside %s; trials unlabelled", fpath.name)
    else:
        with csv_path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                spos.append(_match_freq(row.get("Selected SPO", "")))

    # Decide how many trial<->row pairs to trust.
    n_trials, n_rows = len(trial_starts), len(spos)
    if not (n_trials and n_rows):
        n = 0
    else:
        drift = abs(n_rows - n_trials) / n_trials
        if n_rows != n_trials:
            (log.warning if drift <= 0.10 else log.error)(
                "Trial/CSV mismatch in %s: %d 'Trial Started' markers vs "
                "%d rows (%.0f%% drift)%s",
                fpath.name,
                n_trials,
                n_rows,
                drift * 100,
                "; truncating" if drift <= 0.10 else "; dropping labels",
            )
        n = min(n_trials, n_rows) if drift <= 0.10 else 0

    onsets, descs = [], []
    for k in range(n):
        if spos[k] is not None:
            onsets.append(float(marker_ts[trial_starts[k]]))
            descs.append(spos[k])

    return _build_raw(
        eeg_stream,
        mne.Annotations(
            onset=np.asarray(onsets, dtype=float),
            duration=np.full(len(onsets), _TRIAL_DURATION_S, dtype=float),
            description=np.asarray(descs, dtype="U16"),
        ),
    )


def _load_personalization_run(fpath):
    """T1 XDF -> Raw with one ``"10"``-labelled annotation per stimulus presentation.

    Each ``ssvep,...,ContrastXSizeY`` Unity marker opens a trial; the
    duration runs to the next ``"getting score"`` marker (which signals
    the start of the rating phase). All 12 personalization stimuli flicker
    at 10 Hz, so the visual condition is not preserved as an event label
    -- consume the raw Unity marker stream directly for per-stimulus access.
    """
    eeg_stream, marker_stream = _load_xdf_streams(fpath)
    marker_ts, markers = _read_unity_markers(marker_stream)

    # End-of-stim markers, in chronological order (pyxdf emits sorted timestamps).
    end_times = np.asarray(
        [t for t, m in zip(marker_ts, markers) if m == "getting score"], dtype=float
    )

    onsets, durations = [], []
    for ts, marker in zip(marker_ts, markers):
        # Markers look like "ssvep,2,1,10, ContrastXSizeY"; we only care about
        # the trailing stimulus token.
        token = marker.rsplit(",", 1)[-1].strip()
        if token not in _PERSONALIZATION_LABELS:
            continue
        j = np.searchsorted(end_times, ts, side="right")
        if j < len(end_times):
            onsets.append(float(ts))
            durations.append(float(end_times[j] - ts))

    return _build_raw(
        eeg_stream,
        mne.Annotations(
            onset=np.asarray(onsets, dtype=float),
            duration=np.asarray(durations, dtype=float),
            description=np.asarray([_PERSONALIZATION_FREQ] * len(onsets), dtype="U16"),
        ),
    )


def _match_freq(text):
    """Map a ``Selected SPO`` cell (e.g. ``"6.25"``, ``"11.11"``) to a game-event key."""
    try:
        f = float((text or "").strip())
    except ValueError:
        return None
    for key in _GAME_EVENTS:
        if abs(float(key) - f) < 0.05:
            return key
    return None
