"""
=====================
When a pipeline fails
=====================

By default, an error in one pipeline stops the whole evaluation. With
``error_score``, a pipeline that fails in ``fit`` gets that score and the others
go on. :func:`moabb.benchmark` takes the same parameter."""

# Authors: MOABB contributors
#
# License: BSD (3-clause)

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline

from moabb.datasets.fake import FakeDataset
from moabb.evaluations import CrossSubjectEvaluation
from moabb.paradigms import LeftRightImagery
from moabb.pipelines.features import LogVariance


###############################################################################
# LDA alone fails: it expects one row of features per trial and gets an epoch.

pipelines = {
    "LogVar + LDA": make_pipeline(LogVariance(), LDA()),
    "LDA": make_pipeline(LDA()),
}
evaluation = CrossSubjectEvaluation(
    paradigm=LeftRightImagery(),
    datasets=[FakeDataset(["left_hand", "right_hand"], n_subjects=2)],
    error_score=np.nan,  # the default is "raise"
    overwrite=True,  # otherwise a rerun keeps the NaN
    suffix="failing_pipeline",  # overwrite empties only this results file
)
results = evaluation.process(pipelines)

###############################################################################
# Each error is logged as a warning, and only the scores of LDA are missing.

print(results[["subject", "session", "pipeline", "score"]])
