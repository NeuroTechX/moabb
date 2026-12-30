"""Recover the motor imagery trials in Bondi et al. (2025) at 250 Hz."""

from collections import Counter
from statistics import median

import pandas as pd


_SFREQ = 250
_PERIOD = 5 * _SFREQ  # 2 s fixation and 3 s of paced imagery
_BEAT = _SFREQ // 2
_CODES = {
    "instruction_motor_imagery": "S48",
    "instruction_motor_execution": "S32",
    "right_hand_motor_imagery": "S2",
    "left_hand_motor_imagery": "S4",
    "right_foot_motor_imagery": "S6",
}


def _collapse_block(cue, markers):
    """Partition by time, then check the 2 Hz train in each trial."""
    # The first beat follows 2 s of text and 2 s of fixation. Observed
    # latencies are 3.636-3.932 s. Put boundaries *inside* the fixation,
    # one second before nominal onset, so dropped beats never shift a trial.
    trials = [[] for _ in range(4)]
    for sample, _ in markers:
        slot = (sample - cue - 3 * _SFREQ) // _PERIOD
        if not 0 <= slot < 4:
            raise ValueError(f"Imagery marker outside the block at sample {sample}")
        trials[slot].append(sample)
    if not all(trials):
        raise ValueError(f"Missing entire imagery trial after cue at sample {cue}")
    labels = {label for _, label in markers}
    if len(labels) != 1:
        raise ValueError(f"Inconsistent imagery labels after cue at sample {cue}")

    # Estimate the block phase from the observed first beats. A 0.5 s delay
    # caused by a missing first beat falls outside this latency range.
    starts = [samples[0] - i * _PERIOD for i, samples in enumerate(trials)]
    plausible = [s for s in starts if 3.5 * _SFREQ <= s - cue <= 4.1 * _SFREQ]
    if not plausible:
        raise ValueError(f"Cannot locate the first imagery beat after sample {cue}")
    phase = median(plausible)
    for i, samples in enumerate(trials):
        offsets = [s - phase - i * _PERIOD for s in samples]
        beats = Counter(round(x / _BEAT) for x in offsets)
        reasons = []
        if 0 not in beats:
            reasons.append("missing_first_marker")
        if any(k not in beats for k in range(1, 6)):
            reasons.append("missing_marker")
        if any(n > 1 for n in beats.values()):
            reasons.append("duplicate_marker")
        # Allow 40 ms for stimulus jitter and sampling quantization.
        if any(
            not 0 <= round(x / _BEAT) < 6
            or abs(x - round(x / _BEAT) * _BEAT) > 0.04 * _SFREQ
            for x in offsets
        ):
            reasons.append("off_grid_marker")
        yield {
            "sample": samples[0],
            "label": next(iter(labels)),
            "marker_count": len(samples),
            "reason": "|".join(reasons),
            "cue_sample": cue,
            "trial_in_block": i + 1,
        }


def group_imagery_trials(events):
    """Return observed imagery onsets for a single Bondi run.

    Accept the BIDS sample, trial_type and value columns, including instruction
    markers. Samples are zero-based. Report irregular trains without imputing
    missing beats. Reject ambiguous blocks instead of inventing labels or times.
    """
    rows = []
    cue = None
    markers = []
    relevant = events["trial_type"].isin(_CODES)
    codes = events["value"].astype(str).str.replace(r"\s+", "", regex=True)
    if (
        not codes.isin(_CODES.values()).equals(relevant)
        or not (codes[relevant] == events.loc[relevant, "trial_type"].map(_CODES)).all()
    ):
        raise ValueError("Bondi stimulus code and trial_type disagree")
    selected = events.loc[relevant, ["sample", "trial_type"]].copy()
    samples = pd.to_numeric(selected["sample"], errors="raise")
    if not ((samples >= 0) & (samples % 1 == 0)).fillna(False).all():
        raise ValueError("Expected nonnegative integer sample indices")
    selected["sample"] = samples.astype(int)
    for sample, kind in selected.sort_values("sample").itertuples(index=False):
        if kind.startswith("instruction_"):
            if cue is not None:
                rows.extend(_collapse_block(cue, markers))
            cue = sample if kind == "instruction_motor_imagery" else None
            markers = []
        elif cue is None:
            raise ValueError(f"Imagery marker without imagery cue at sample {sample}")
        else:
            markers.append((sample, kind.removesuffix("_motor_imagery")))
    if cue is not None:
        rows.extend(_collapse_block(cue, markers))
    if not rows:
        raise ValueError("No Bondi imagery trials found")
    return pd.DataFrame(rows)
