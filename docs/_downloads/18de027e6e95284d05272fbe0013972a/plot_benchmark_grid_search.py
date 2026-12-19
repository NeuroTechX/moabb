"""
========================================
Benchmarking with MOABB with Grid Search
========================================

This example shows how to use MOABB to benchmark a set of pipelines
on all available datasets. In particular we run the Gridsearch to select the best hyperparameter of some pipelines
and save the gridsearch.
For this example, we will use only one dataset to keep the computation time low, but this benchmark is designed
to easily scale to many datasets.
"""

# Authors: Igor Carrara <igor.carrara@inria.fr>
#
# License: BSD (3-clause)

import matplotlib.pyplot as plt

from moabb import benchmark, set_log_level
from moabb.analysis.chance_level import chance_by_chance
from moabb.analysis.plotting import score_plot
from moabb.paradigms import LeftRightImagery


set_log_level("info")

###############################################################################
# In this example, we will use only the dataset 'Zhou 2016'.
#
# Running the benchmark
# ---------------------
#
# The benchmark is run using the ``benchmark`` function. You need to specify the
# folder containing the pipelines to use, the kind of evaluation and the paradigm
# to use. By default, the benchmark will use all available datasets for all
# paradigms listed in the pipelines. You could restrict to specific evaluation and
# paradigm using the ``evaluations`` and ``paradigms`` arguments.
#
# To save computation time, the results are cached. If you want to re-run the
# benchmark, you can set the ``overwrite`` argument to ``True``.
#
# It is possible to indicate the folder to cache the results and the one to save
# the analysis & figures. By default, the results are saved in the ``results``
# folder, and the analysis & figures are saved in the ``benchmark`` folder.

# In the results folder we will save the gridsearch evaluation
# When write the pipeline in ylm file we need to specify the parameter that we want to test, in format
# pipeline-name__estimator-name_parameter. Note that pipeline and estimator names MUST
# be in lower case (no capital letters allowed).
# If the grid search is already implemented it will load the previous results
#
# Optional: CodeCarbon Configuration for GridSearch Benchmarks
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Grid search can be computationally expensive. You may want to track emissions
# during the optimization process. Configure CodeCarbon as needed:
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'tracking_mode': 'machine',
#         'output_methods': ['csv'],
#         'output_file': 'gridsearch_emissions.csv',
#         'log_level': 'info'
#     }
#
# With ``tracking_mode='machine'``, CodeCarbon will track the entire machine's
# power consumption, which is useful for benchmarking.

results = benchmark(
    pipelines="./pipelines_grid/",
    evaluations=["WithinSession"],
    paradigms=["LeftRightImagery"],
    include_datasets=["Zhou2016"],
    results="./results/",
    overwrite=False,
    output="./benchmark/",
    suffix="benchmark_grid",
    plot=False,
)

###############################################################################
# Benchmark prints a summary of the results. Detailed results are saved in a
# pandas dataframe, and can be used to generate figures. The analysis & figures
# are saved in the ``benchmark`` folder.

###############################################################################
# Compute chance levels for the dataset used in the benchmark.

paradigm = LeftRightImagery()
chance_levels = chance_by_chance(results, alpha=[0.05, 0.01])

score_plot(results, chance_level=chance_levels)
plt.show()

###############################################################################
# Sharing trial covariances during a grid search
# ----------------------------------------------
#
# If every classifier uses the same per-trial covariance estimator, compute
# each covariance once with the evaluation's ``postprocess_pipeline``. The
# resulting matrices are inputs to every fold and search candidate. CSP learns
# from training labels, and tangent space learns a reference matrix from the
# training trials. Keep both steps inside their respective pipelines.
#
# .. code-block:: python
#
#     from pyriemann.estimation import Covariances
#     from pyriemann.spatialfilters import CSP
#     from pyriemann.tangentspace import TangentSpace
#     from sklearn.pipeline import make_pipeline
#     from sklearn.svm import SVC
#
#     from moabb.datasets import PhysionetMI
#     from moabb.evaluations import WithinSessionEvaluation
#     from moabb.paradigms import LeftRightImagery
#
#     evaluation = WithinSessionEvaluation(
#         paradigm=LeftRightImagery(),
#         datasets=[PhysionetMI(subjects=[1, 2], imagined=True, executed=False)],
#         random_state=42,
#         suffix="imagery-oas-grid-v1",
#     )
#     classifiers = {
#         "CSP": make_pipeline(CSP(), SVC()),
#         "Tangent space": make_pipeline(TangentSpace(), SVC()),
#     }
#     grids = {
#         "CSP": {"csp__nfilter": [2, 4, 6], "svc__C": [0.5, 1, 1.5]},
#         "Tangent space": {"svc__C": [0.5, 1, 1.5]},
#     }
#     scores = evaluation.process(
#         classifiers, param_grid=grids, postprocess_pipeline=Covariances(estimator="oas")
#     )
#
# The default evaluation reuses saved scores on a repeat call. Use a fresh
# ``suffix`` when changing the search grid or split so the new experiment
# computes its own scores.
#
# To use the top-level :func:`moabb.benchmark` with a single pipeline, place
# the per-trial transform before an inner search over the learned steps.
# This computes the training covariances once per outer fold. The code below
# uses MOABB's within-session AUC scorer and three shuffled inner folds.
#
# .. code-block:: python
#
#     from sklearn.model_selection import GridSearchCV, StratifiedKFold
#
#     from moabb import benchmark
#     from moabb.datasets import BNCI2014_001
#
#     search = GridSearchCV(
#         classifiers["CSP"],
#         {
#             "csp__nfilter": list(range(2, 9)),
#             "svc__C": [0.5, 1, 1.5],
#             "svc__kernel": ["rbf", "linear"],
#         },
#         scoring=LeftRightImagery().scoring,
#         cv=StratifiedKFold(3, shuffle=True, random_state=42),
#         n_jobs=1,
#         return_train_score=True,
#     )
#     config = {
#         "name": "CSP + SVM Grid",
#         "paradigms": ["LeftRightImagery"],
#         "pipeline": make_pipeline(Covariances(estimator="oas"), search),
#     }
#     scores = benchmark(
#         pipelines=[config],
#         evaluations=["WithinSession"],
#         include_datasets=[BNCI2014_001(subjects=[1])],
#         n_jobs=1,
#     )
