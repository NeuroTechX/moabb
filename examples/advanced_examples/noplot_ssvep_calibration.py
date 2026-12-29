"""
How much labeled calibration does SSVEP transfer need?
======================================================

Install ``pip install 'metabci[brainda]==0.2.0'`` for least-squares
transformation (LST) and similarity-constrained TRCA. Use participant 1
as the source and reserve the final five trials of each frequency from
participant 2 for every comparison. Nakanishi groups trials by frequency
in the archive, so this tests calibration size, not chronological drift.
"""

import numpy as np
from metabci.brainda.algorithms.decomposition.sceTRCA import SC_TRCA
from metabci.brainda.algorithms.transfer_learning import LST

from moabb.datasets import Nakanishi2015
from moabb.paradigms import SSVEP
from moabb.pipelines import SSVEP_CCA, SSVEP_SSCOR, SSVEP_TDCA, SSVEP_TRCA, utils


epochs, y, meta = SSVEP(n_classes=12, fmin=5, fmax=100, tmax=2).get_data(
    Nakanishi2015(), subjects=[1, 2], return_epochs=True
)
source = np.flatnonzero(meta.subject == 1)
y = y.astype(float)
freqs = np.unique(y[source])
target = np.stack([np.flatnonzero((meta.subject == 2) & (y == f)) for f in freqs])
test = target[:, -5:].ravel()
assert len(target[0]) >= 15
# Match the single band used internally by MOABB's template classifiers.
X = utils.filterbank(epochs.get_data(units="uV"), epochs.info["sfreq"], 0, freqs)
cca = SSVEP_CCA().fit(epochs[source], y[source])
refs = np.stack([cca.Yf[f] for f in freqs])
print("No calibration", np.mean(cca.predict(epochs[test]) == y[test]))


def similarity_score(train, labels):
    model = SC_TRCA().fit(train, labels, refs)
    _, ensemble = model.predict(X[test])
    assert np.isfinite(model.erou).all()
    return np.mean(ensemble == y[test])


print("Source only", similarity_score(X[source], y[source]))
for budget in (1, 2, 5, 10):
    train = target[:, :budget].ravel()
    assert not np.intersect1d(train, test).size
    aligned = LST().fit(X[train], y[train]).transform(X[source], y[source])
    print(budget, "LST source to target", similarity_score(aligned, y[source]))
    if budget >= 2:  # TRCA needs repeated trials per class.
        print(budget, "sc-eTRCA", similarity_score(X[train], y[train]))
        for classifier in (SSVEP_TRCA, SSVEP_SSCOR, SSVEP_TDCA):
            model = classifier(n_fbands=1).fit(epochs[train], y[train])
            print(
                budget,
                classifier.__name__,
                np.mean(model.predict(epochs[test]) == y[test]),
            )
