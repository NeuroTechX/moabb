"""
Detect incorrect speller feedback on held-out runs
==================================================

Estimate how many incorrect selections a feedback veto would catch and how
often it would reject a correct selection. These labels describe the feedback
actually presented to the participant, including simulated errors.
"""

from mne.decoding import Vectorizer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from moabb.datasets import Mainsah2025_C_ErrP
from moabb.evaluations import trial_predictions
from moabb.paradigms import CognitiveTask


X, y, meta = CognitiveTask(fmin=1, fmax=20, resample=64).get_data(
    Mainsah2025_C_ErrP(), subjects=[1]
)
groups = meta.groupby(["session", "run"]).ngroup()
splits = GroupKFold(5).split(X, y, groups)
model = make_pipeline(
    Vectorizer(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
)
trials = trial_predictions(model, X, y, meta, splits)
print(trials.head())
print(confusion_matrix(trials.truth, trials.prediction, labels=["correct", "error"]))
# Save with trials.to_csv("feedback.csv", index=False) to reuse without refitting.
