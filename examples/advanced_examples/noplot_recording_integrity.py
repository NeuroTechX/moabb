"""
Check recording identity before splitting subjects
==================================================

Audit the runs selected by a loader. Kalunga2016 has a recording shared by
subjects 3 and 7, so check which copies survive on each provider. The example
downloads both versions. A digest detects identical decoded EEG within a
provider. Re-encoding can change the samples slightly, so compare values,
event timing and channel order directly across providers.
"""

import os
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from moabb.datasets import Kalunga2016


def recordings(dataset, subject, provider):
    """Collect EEG and event identities for one participant at a time."""
    with patch.dict(os.environ, MOABB_DOWNLOAD_PROVIDER=provider):
        sessions = dataset.get_data([subject])[subject]
    return {
        (subject, session, run): raw
        for session, runs in sessions.items()
        for run, raw in runs.items()
    }


def events(raw, dataset):
    return [
        (
            round((event["onset"] - raw.first_time) * raw.info["sfreq"]),
            event["description"],
        )
        for event in raw.annotations
        if event["description"] in dataset.event_id
    ]


def audit(dataset, subjects):
    seen = {}
    for subject in subjects:
        upstream = recordings(dataset, subject, "upstream")
        mirror = recordings(dataset, subject, "nemar")
        assert upstream.keys() == mirror.keys()
        for key, raw in upstream.items():
            other = mirror[key]
            assert raw.info["sfreq"] == other.info["sfreq"]
            evs = events(raw, dataset)
            assert evs and evs == events(other, dataset)
            raw.pick("eeg")
            other.pick("eeg")
            assert raw.ch_names == other.ch_names
            X, Y = raw.get_data(), other.get_data()
            assert X.shape == Y.shape
            print(key, "max absolute difference (µV)", np.max(abs(X - Y)) * 1e6)
            for provider, data in [("upstream", X), ("nemar", Y)]:
                identity = provider, data.shape, sha256(data.tobytes()).digest()
                if identity in seen:
                    print(provider, "identical EEG", seen[identity], key)
                seen.setdefault(identity, key)


audit(Kalunga2016(), [3, 7])
