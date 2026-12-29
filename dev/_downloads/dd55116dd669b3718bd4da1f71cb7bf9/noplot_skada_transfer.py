"""
Cross-system calibration with and without labels
=====================================================

Train on Cho2017 and Lee2019_MI, then test on PhysionetMI. Compare a
source-only classifier with correlation alignment (CORAL) using the first
target run without labels. Also give LDA one, two or five labeled trials
per class from the first run. Test every model on the same later runs.

Install the optional dependency with ``pip install skada==0.6.0``. This
example uses one participant per dataset to illustrate the protocol.
Participant and recording system both change, so scores cannot isolate
a device effect.
"""

import numpy as np
from skada import CORAL
from skada.utils import source_target_merge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

from moabb.datasets import Cho2017, Lee2019_MI, PhysionetMI
from moabb.paradigms import LeftRightImagery
from moabb.pipelines import LogVariance


# Use the same motor electrodes, in the same order, and three seconds of EEG.
paradigm = LeftRightImagery(channels=["C3", "Cz", "C4"], resample=250, tmax=3)


def load(dataset):
    X, labels, metadata = paradigm.get_data(dataset, subjects=[1])
    features = LogVariance().transform(X[:, :, :750])
    return features, (labels == "right_hand").astype(int), metadata


cho, y_cho, _ = load(Cho2017())
lee, y_lee, _ = load(Lee2019_MI(sessions=[1]))
source = np.concatenate([cho, lee])
labels = np.concatenate([y_cho, y_lee])
target, truth, metadata = load(PhysionetMI())
calibration = metadata.run == metadata.run.iloc[0]
test = target[~calibration]

##############################################################################
# Passing None masks all target labels in the training data. Holding out
# entire runs also keeps the continuous filtering separate from calibration.

X, y, domains = source_target_merge(source, target[calibration], labels, None)
assert np.all(y[domains < 0] == -1) and len(test) > 0
baseline = LinearDiscriminantAnalysis().fit(source, labels)
adapted = CORAL(LinearDiscriminantAnalysis()).fit(X, y, sample_domain=domains)
models = {"Source only": baseline, "Unlabeled CORAL": adapted}
for n in (1, 2, 5):
    selected = np.concatenate(
        [
            np.flatnonzero(calibration & (truth == label))[:n]
            for label in np.unique(labels)
        ]
    )
    assert len(selected) == 2 * n
    models[f"{n} per class"] = LinearDiscriminantAnalysis().fit(
        np.vstack([source, target[selected]]), np.r_[labels, truth[selected]]
    )
for name, model in models.items():
    score = balanced_accuracy_score(truth[~calibration], model.predict(test))
    print(f"{name} balanced accuracy {score:.1%}")
