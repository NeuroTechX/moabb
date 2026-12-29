"""
Replay continuous SSVEP and count unwanted commands
===================================================

Train on the first Kalunga2016 run. Slide over the entire second run without
access to its cues. Score the first confident command in each recorded
analysis interval and count commands during fixation. No labels are available
for the gaps. The cue order repeats across runs, including grouped rest trials.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from moabb.datasets import Kalunga2016


dataset = Kalunga2016()
runs = dataset.get_data([1])[1]["0"]


def stream(raw):
    """Return one-second spectral features every quarter second."""
    fs = int(raw.info["sfreq"])
    windows = np.lib.stride_tricks.sliding_window_view(
        raw.get_data(picks="eeg", units="uV"), fs, axis=-1
    )[:, :: fs // 4]
    # Remove DC and apply a Hann taper before computing the 1-second FFT.
    taper = np.hanning(fs)
    centered = (windows - windows.mean(axis=-1, keepdims=True)) * taper
    power = abs(np.fft.rfft(centered, axis=-1)) ** 2
    features = np.log1p(power[:, :, [13, 17, 21, 26, 34, 42]].mean(axis=0))
    ends = 1 + np.arange(len(features)) * (fs // 4) / fs
    return ends, features


def intervals(raw, ends):
    for event in raw.annotations:
        if event["description"] in dataset.event_id:
            onset = event["onset"] - raw.first_time
            start, end = dataset.interval
            # Each 1-second window spans [t_end - 1, t_end]; require it inside [start, end].
            yield (
                event["description"],
                (ends >= onset + start + 1.0) & (ends <= onset + end),
            )


times, X = stream(runs["0"])
labels = np.full(len(X), "", dtype=object)
for label, window in intervals(runs["0"], times):
    labels[window] = label
train = labels != ""
model = LogisticRegression(solver="newton-cholesky").fit(X[train], labels[train])
times, X = stream(runs["1"])
proba = model.predict_proba(X)
commands = model.classes_[proba.argmax(1)]
commands[proba.max(1) < 0.8] = "rest"
truth, predictions = [], []
for label, window in intervals(runs["1"], times):
    hits = np.flatnonzero(window & (commands != "rest"))
    truth.append(label)
    predictions.append(commands[hits[0]] if hits.size else "rest")
order = ["rest", "13", "17", "21"]
print("Rows are cues, columns are first commands", order)
print(confusion_matrix(truth, predictions, labels=order))
