"""
How robust is motor imagery decoding to missing or noisy electrodes?
====================================================================

Fit once per sensor set on the training session and compare identical test
trials. Eye signals alone are a control for non-neural cues. The perturbations
affect only the test session. No synthetic training trials are generated.
"""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery
from moabb.pipelines import LogVariance


epochs, y, meta = LeftRightImagery().get_data(
    BNCI2014_001(return_all_modalities=True), subjects=[1], return_epochs=True
)
train = (meta.session == "0train").to_numpy()
test = (meta.session == "1test").to_numpy()
assert train.any() and test.any() and not np.any(train & test)
for picks in (["eog"], ["eeg", "eog"], ["eeg"]):
    X = epochs.get_data(picks=picks)
    model = make_pipeline(
        LogVariance(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    )
    model.fit(X[train], y[train])
    print(picks, model.score(X[test], y[test]))
    if picks == ["eeg"]:
        damaged = epochs[test].pick("eeg")
        damaged.info["bads"] = ["C3"]
        repaired = damaged.interpolate_bads().get_data()
        print("Interpolated C3", model.score(repaired, y[test]))
        noisy = X[test].copy()
        noisy[:, damaged.ch_names.index("C3")] += np.random.default_rng(42).normal(
            scale=20e-6, size=noisy[:, 0].shape
        )
        print("C3 with 20 µV RMS noise", model.score(noisy, y[test]))
