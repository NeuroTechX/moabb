"""Shared utility functions for the moabb.analysis package."""

from __future__ import annotations

import math
import re


_RAISE = object()  # sentinel distinct from None


def _match_int(s, default=_RAISE):
    """Match the first integer in a string.

    Parameters
    ----------
    s : str
        String to search for an integer.
    default : int, None, or _RAISE, optional
        Value to return if no integer is found.  The default sentinel
        ``_RAISE`` causes an ``AssertionError``; any other value
        (including ``None``) is returned as-is.

    Returns
    -------
    int or default
        The first integer found in the string, or *default* if not found.
    """
    match = re.search(r"(\d+)", str(s))
    if match is None:
        if default is not _RAISE:
            return default
        raise AssertionError(f"Cannot parse number from '{s}'")
    return int(match.group(1))


def _match_float(s):
    """Match the first float in a string."""
    match = re.search(r"(\d+\.?\d*)", str(s))
    assert match, f"Cannot parse float from '{s}'"
    return float(match.group(1))


def _compute_n_trials(row, paradigm):
    """Compute the number of trials of one subject from a summary table row.

    ``#Trials / class`` in the ``summary_*.csv`` tables counts the trials of
    one subject over all of that subject's sessions and runs, so the result is
    the number of trials per subject, not per session: it must not be
    multiplied by ``#Sessions`` or ``#Runs`` again.

    Parameters
    ----------
    row : dict
        A dataset's ``_summary_table`` dictionary.
    paradigm : str
        The dataset paradigm (e.g. ``"imagery"``, ``"p300"``).

    Returns
    -------
    int or None
        Number of trials per subject (all classes, sessions and runs
        together), or None if parsing fails.
    """
    if paradigm in ("imagery", "ssvep", "cognitive", "imagined_speech"):
        trials_per_class = _match_int(row.get("#Trials / class", ""), default=None)
        n_classes = _match_int(row.get("#Classes", ""), default=None)
        if trials_per_class is not None and n_classes is not None:
            return trials_per_class * n_classes
    elif paradigm == "rstate":
        n_classes = _match_int(row.get("#Classes", ""), default=None)
        n_blocks = _match_int(row.get("#Blocks / class", ""), default=None)
        if n_classes is not None and n_blocks is not None:
            return n_classes * n_blocks
    elif paradigm == "cvep":
        trials_per_class = _match_int(row.get("#Trials / class", ""), default=None)
        n_trial_classes = _match_int(row.get("#Trial classes", ""), default=None)
        if trials_per_class is not None and n_trial_classes is not None:
            return trials_per_class * n_trial_classes
    else:  # p300
        trial_str = row.get("#Trials / class", "")
        match = re.search(r"~?(\d+)\s+(?:NT|T)\s*/\s*~?(\d+)\s+(?:T|NT)", str(trial_str))
        if match is not None:
            return int(match.group(1)) + int(match.group(2))
        return _match_int(trial_str, default=None)
    return None


def _parse_positive_float(val) -> float | None:
    """Return *val* as a positive finite float, or ``None`` if not a single number."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0 else None


def _compute_epoch_time_min(row, paradigm) -> float | None:
    """Compute total epoched duration across a dataset in minutes.

    Uses ``Total_trials * Trials length (s) / 60`` when ``Total_trials`` is a
    positive number, otherwise ``#Subj * trials_per_subject * Trials length (s) / 60``.
    Returns ``None`` when either trial count or trial length varies or is not a
    single numeric value (e.g. ``"varies"`` or a range like ``"2-30"``).
    """
    trial_len = _parse_positive_float(row.get("Trials length (s)"))
    if trial_len is None:
        return None

    total_trials = _parse_positive_float(row.get("Total_trials"))
    if total_trials is None:
        n_subj = _parse_positive_float(row.get("#Subj"))
        if n_subj is None:
            return None
        if paradigm == "p300":
            trial_str = str(row.get("#Trials / class", "")).strip()
            match = re.match(r"^~?(\d+)\s+(?:NT|T)\s*/\s*~?(\d+)\s+(?:T|NT)$", trial_str)
            if match is not None:
                trials_per_subj = float(int(match.group(1)) + int(match.group(2)))
            else:
                match_all = re.match(r"^~?(\d+(?:\.\d+)?)\s+All$", trial_str)
                trials_per_subj = float(match_all.group(1)) if match_all else None
        elif paradigm == "rstate":
            n_classes = _parse_positive_float(row.get("#Classes"))
            n_blocks = _parse_positive_float(row.get("#Blocks / class"))
            trials_per_subj = n_classes * n_blocks if n_classes and n_blocks else None
        elif paradigm == "cvep":
            n_trial_classes = _parse_positive_float(row.get("#Trial classes"))
            tpc_str = str(row.get("#Trials / class", "")).strip()
            if "/" in tpc_str:
                parts = [_parse_positive_float(p) for p in tpc_str.split("/")]
                trials_per_subj = (
                    sum(parts)
                    if n_trial_classes
                    and len(parts) == int(n_trial_classes)
                    and all(p is not None for p in parts)
                    else None
                )
            else:
                per_class = _parse_positive_float(tpc_str)
                trials_per_subj = (
                    n_trial_classes * per_class if n_trial_classes and per_class else None
                )
        else:
            n_classes = _parse_positive_float(row.get("#Classes"))
            per_class = _parse_positive_float(row.get("#Trials / class"))
            trials_per_subj = n_classes * per_class if n_classes and per_class else None
        total_trials = n_subj * trials_per_subj if trials_per_subj else None

    if total_trials is None:
        return None
    return round(total_trials * trial_len / 60.0, 2)
