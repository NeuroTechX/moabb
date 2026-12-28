"""
Decode c-VEP symbols with Bayesian stopping
===========================================

Install ``pip install 'moabb[pyntbci]'`` and set ``MOABB_DOWNLOAD_PROVIDER=nemar``.
Use the first two fixed-length Thielen2015 runs to learn the response
and stopping rule. Replay the last run in 100 ms steps. Times exclude
processing, feedback and cue delays.
"""

import numpy as np
from pyntbci.classifiers import rCCA
from pyntbci.stopping import BayesStopping
from scipy.signal import butter, sosfilt

from moabb.datasets import Thielen2015


def trials(raw):
    """Recover symbols and 120 Hz stimulation from the bit annotations."""
    ann = raw.annotations
    bits = np.isin(ann.description, ["0.0", "1.0"])
    labels = np.array([str(e.get("trial_id")) for e in ann.extras])[bits]
    starts = np.flatnonzero(np.char.isnumeric(labels))
    assert np.array_equal(starts, np.arange(0, bits.sum(), 504))
    codes = ann.description[bits].astype(float).reshape(-1, 504)
    # Filter continuously with past samples only. Sample twice per bit.
    fs = raw.info["sfreq"]
    sos = butter(4, [2, 40], fs=fs, btype="bandpass", output="sos")
    eeg = sosfilt(sos, raw.get_data(picks=["O1", "Oz", "O2", "POz"], units="uV"), axis=-1)
    onsets = raw.time_as_index(
        ann.onset[bits][starts] - raw.first_time, use_rounding=True
    )
    samples = onsets[:, None] + (np.arange(2 * codes.shape[1]) * fs / 240).astype(int)
    return eeg[:, samples].transpose(1, 0, 2), labels[starts].astype(int), codes


runs = Thielen2015().get_data([1])[1]["0"]
X, y, codes = map(np.concatenate, zip(trials(runs["0"]), trials(runs["1"])))
test, truth, _ = trials(runs["2"])
# Index the codebook by symbol using only training runs.
classes, first = np.unique(y, return_index=True)
assert np.array_equal(classes, np.arange(36))
stimulus = codes[first, :126]
assert np.array_equal(codes, np.tile(stimulus[y], (1, 4)))
model = rCCA(
    stimulus=np.repeat(stimulus, 2, axis=1),
    fs=240,
    event="refe",
    encoding_length=0.3,
    score_metric="inner",
)
# Compare a threshold alone with the additional estimated false alarm
# and detection constraints of BDS1. A timeout is an abstention.
stop = BayesStopping(model, segment_time=0.1, fs=240).fit(X, y)
assert np.isfinite(stop.eta_).all()
print("Fixed accuracy", (model.predict(test) == truth).mean())
for method in ("bds0", "bds1"):
    stop.set_params(method=method)
    decision = np.full(len(test), -1)
    seconds = np.full(len(test), test.shape[-1] / stop.fs)
    for i, chunk in enumerate(np.split(test, len(stop.eta_), axis=-1)):
        prediction = stop.predict(chunk, running=True, reset=i == 0)
        new = (decision == -1) & (prediction != -1)
        decision[new] = prediction[new]
        seconds[new] = (i + 1) * stop.segment_time
    accepted = decision != -1
    print(method, "coverage", accepted.mean(), "mean window (s)", seconds.mean())
    print("Correct among accepted", (decision == truth).sum(), "of", accepted.sum())
