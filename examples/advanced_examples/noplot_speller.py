"""
How many flashes does a P300 speller need?
==========================================

Decode a cell by adding evidence for each row and column across repetitions.
Hold out whole selections so overlapping flash epochs stay together. Compare
xDAWN and shrinkage LDA with optional MetaBCI classifiers
(``pip install 'metabci[brainda]==0.2.0'``). These offline scores use zero-phase
filtering and 600 ms epochs spanning subsequent flashes. They cannot
measure online stopping latency.
"""

import numpy as np
from metabci.brainda.algorithms.decomposition import DCPM, SKLDA, STDA
from mne.decoding import Vectorizer
from pyriemann.spatialfilters import Xdawn
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from moabb.datasets import BNCI2014_008
from moabb.paradigms import P300


def cell_accuracy(scores, flashes, targets, shape):
    """Fraction of selections with both axes correct after each repetition."""
    # Each repetition visits every row and column once, in random order.
    order = flashes.argsort(axis=-1)
    assert np.all(np.take_along_axis(flashes, order, -1) == np.arange(sum(shape)))

    def ordered(values):
        return np.take_along_axis(values.reshape(flashes.shape), order, -1)

    evidence = ordered(scores).cumsum(axis=1)
    assert np.isfinite(evidence).all()
    truth = ordered(targets)
    assert np.all(truth == truth[:, :1])
    correct = []
    for axis in (slice(None, shape[0]), slice(shape[0], None)):
        assert np.all(truth[:, :, axis].sum(-1) == 1)
        correct.append(evidence[:, :, axis].argmax(-1) == truth[:, :, axis].argmax(-1))
    return np.logical_and(*correct).mean(axis=0)


def speller(subject):
    """Read the 6 by 6 layout from BNCI's single run per subject."""
    dataset = BNCI2014_008()
    raw = dataset.get_data([subject])[subject]["0"]["0"]
    epochs, labels, _ = P300(tmax=0.6, fmin=1, fmax=20).get_data(
        dataset, subjects=[subject], return_epochs=True
    )
    onsets = epochs.events[:, 0] - raw.first_samp
    blocks = np.cumsum(np.r_[0, np.diff(onsets) > raw.info["sfreq"]])
    assert np.all(np.bincount(blocks) == 120)
    # Codes 3 to 8 identify rows and 9 to 14 identify columns.
    flashes = raw.get_data(picks=["Flash stim"])[0, onsets].astype(int) - 3
    X = epochs.get_data(units="uV")
    y = (labels == "Target").astype(int)
    splits = list(GroupKFold(5).split(X, y, blocks))
    return X, y, splits, flashes.reshape(-1, 10, 12)


X, y, splits, flashes = speller(1)
lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
model = make_pipeline(Xdawn(nfilter=2), Vectorizer(), lda)

##############################################################################
# MetaBCI STDA requires balanced training batches. Use the same training rows
# for each comparison and leave every held-out selection intact. Average five
# time bins to bound SKLDA's per-trial covariance size.

rng = np.random.default_rng(42)
balanced = []
for train, test in splits:
    positive = train[y[train] == 1]
    negative = rng.choice(train[y[train] == 0], len(positive), replace=False)
    balanced.append((np.r_[positive, negative], test))
for name, cv in [("xDAWN (full)", splits), ("xDAWN (balanced)", balanced)]:
    scores = cross_val_predict(model, X, y, cv=cv, method="decision_function")
    print(name, cell_accuracy(scores, flashes, y, (6, 6)))

bins = X.reshape(len(X), X.shape[1], 5, -1).mean(-1)
for model, data in [
    (DCPM(), X),
    (STDA(L=2, max_iter=30), bins),
    (SKLDA(), bins.reshape(len(X), -1)),
]:
    scores = np.empty(len(y))
    for train, test in balanced:
        out = clone(model).fit(data[train], y[train]).transform(data[test])
        # DCPM gives one correlation per class.
        scores[test] = (
            out[:, 1] - out[:, 0] if out.ndim == 2 and out.shape[1] == 2 else out.ravel()
        )
    print(type(model).__name__, cell_accuracy(scores, flashes, y, (6, 6)))
