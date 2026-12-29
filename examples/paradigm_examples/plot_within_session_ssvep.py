"""
=====================
Within Session SSVEP
=====================

Estimate three-class SSVEP accuracy on Kalunga2016 with CCA.

The within-session evaluation assesses the performance of a classification
pipeline using a 5-fold cross-validation. The reported metric (here, accuracy)
is the average across folds.
"""

# Authors: Sylvain Chevallier <sylvain.chevallier@uvsq.fr>
#
# License: BSD (3-clause)

import warnings

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import make_pipeline

import moabb
from moabb.datasets import Kalunga2016
from moabb.evaluations import WithinSessionEvaluation
from moabb.paradigms import SSVEP
from moabb.pipelines import SSVEP_CCA


warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=RuntimeWarning)
moabb.set_log_level("info")

###############################################################################
# Loading Dataset
# ---------------
#
# Load 2 subjects of Kalunga2016 dataset

dataset = Kalunga2016(subjects=[1, 3])

##############################################################################
# Keep the 13, 17 and 21 Hz classes. CCA needs these frequencies to build
# its reference signals, so preserve the original labels with ``mne_labels=True``.

paradigm = SSVEP(fmin=10, fmax=40, n_classes=3)
pipeline = {"CCA": make_pipeline(SSVEP_CCA(n_harmonics=3))}
evaluation = WithinSessionEvaluation(
    paradigm=paradigm,
    datasets=dataset,
    suffix="examples",
    overwrite=True,
    return_epochs=True,
    mne_labels=True,
)
results = evaluation.process(pipeline)

print(results.head())

##############################################################################
# Plot Results
# ----------------
#
# Here we plot the results, indicating the score for each subject

plt.figure()
sns.barplot(data=results, y="score", x="session", hue="subject", palette="viridis")

##############################################################################
# And the computation time in seconds

plt.figure()
ax = sns.barplot(data=results, y="time", x="session", hue="subject", palette="Reds")
ax.set_ylabel("Time (s)")
plt.show()
