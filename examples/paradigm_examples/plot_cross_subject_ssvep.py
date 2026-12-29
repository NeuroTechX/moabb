"""
===========================
Cross-Subject SSVEP
===========================
This example shows how to perform a cross-subject analysis on an SSVEP dataset.
We will compare four pipelines :

- Riemannian Geometry
- CCA
- TRCA
- MsetCCA

We compare three-class accuracy across subjects.
"""

# Authors: Sylvain Chevallier <sylvain.chevallier@uvsq.fr>
#
# License: BSD (3-clause)

import warnings

import matplotlib.pyplot as plt
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import moabb
import moabb.analysis.plotting as moabb_plt
from moabb.analysis.chance_level import chance_by_chance
from moabb.datasets import Kalunga2016
from moabb.evaluations import CrossSubjectEvaluation
from moabb.paradigms import SSVEP, FilterBankSSVEP
from moabb.pipelines import SSVEP_CCA, SSVEP_TRCA, ExtendedSSVEPSignal, SSVEP_MsetCCA


warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=RuntimeWarning)
moabb.set_log_level("info")

###############################################################################
# Loading Dataset
# ---------------
#
# Keep the three stimulation frequencies and exclude the resting class.
# CCA and TRCA need 13, 17 and 21 Hz, so keep the original labels with
# ``mne_labels=True``. The trigger codes 2, 4 and 3 are unrelated to frequency.

dataset = Kalunga2016()
paradigm = SSVEP(fmin=10, fmax=42, n_classes=3)
pipelines = {
    "CCA": make_pipeline(SSVEP_CCA(n_harmonics=2)),
    "TRCA": make_pipeline(SSVEP_TRCA(n_fbands=3)),
    "MSET_CCA": make_pipeline(SSVEP_MsetCCA()),
}
evaluation = CrossSubjectEvaluation(
    paradigm=paradigm,
    datasets=dataset,
    overwrite=True,
    return_epochs=True,
    mne_labels=True,
)
results = evaluation.process(pipelines)

###############################################################################
# Riemannian geometry uses a separate array for each stimulation frequency.
# Stack the filtered channels before estimating the covariance matrices.

pipelines_fb = {
    "RG+LogReg": make_pipeline(
        ExtendedSSVEPSignal(),
        Covariances(estimator="lwf"),
        TangentSpace(),
        LogisticRegression(solver="lbfgs"),
    )
}
evaluation_fb = CrossSubjectEvaluation(
    paradigm=FilterBankSSVEP(filters=None, n_classes=3), datasets=dataset, overwrite=True
)
results = pd.concat([results, evaluation_fb.process(pipelines_fb)])

##############################################################################
# Plot Results
# ----------------
#
# Here we display the results using the MOABB score plot with chance level
# annotations. The 3-class SSVEP paradigm has a theoretical chance level
# of 33.3%.

chance_levels = chance_by_chance(results, alpha=[0.05, 0.01])

fig, _ = moabb_plt.score_plot(results, chance_level=chance_levels)
plt.show()
