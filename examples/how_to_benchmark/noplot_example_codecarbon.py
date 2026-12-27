"""
=================================================
Benchmarking with MOABB showing the CO2 footprint
=================================================

Compare four pipelines for left- versus right-hand motor imagery using
`CodeCarbon <https://codecarbon.io/>`__ to track their emissions. Install
the optional dependency with ``pip install "moabb[carbonemission]"`` before
running the example.
"""

# Authors: Igor Carrara <igor.carrara@inria.fr>
#          Bruno Aristimunha <b.aristimunha@gmail.com>
#          Ethan Davis <davise5@uw.edu>
#
# License: BSD (3-clause)

###############################################################################
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from moabb import benchmark, set_log_level
from moabb.analysis.plotting import codecarbon_plot, emissions_summary
from moabb.datasets import BNCI2014_001, Zhou2016
from moabb.paradigms import LeftRightImagery


set_log_level("info")

###############################################################################
# Loading the pipelines
# ---------------------
#
# The four configurations in ``pipelines_codecarbon`` use either common spatial
# patterns (CSP) or tangent space features. Two include a grid search:
# ``CSP + LDA Grid`` tunes the number of spatial filters and ``EN Grid`` tunes
# the elastic net mixing parameter. All four use ROC AUC as the score for
# ``LeftRightImagery``.

pipeline_dir = Path(__file__).with_name("pipelines_codecarbon")

###############################################################################
# Selecting the datasets (optional)
# ---------------------------------
#
# If you want to limit your benchmark on a subset of datasets, you can use the
# ``include_datasets`` and ``exclude_datasets`` arguments. You will need either
# to provide the dataset's object, or a dataset's code. To get the list of
# available dataset's code for a given paradigm, you can use the following
# command:

paradigm = LeftRightImagery()
for d in paradigm.datasets:
    print(d.code)

###############################################################################
# To limit computation, select the first subject in each of two datasets,
# Zhou2016 and BNCI2014_001.
#
# Running the benchmark
# ---------------------
#
# The benchmark is run using the ``benchmark`` function. You need to specify the
# folder containing the pipelines to use, the kind of evaluation and the paradigm
# to use. By default, the benchmark will use all available datasets for all
# paradigms listed in the pipelines. You could restrict to specific evaluation
# and paradigm using the ``evaluations`` and ``paradigms`` arguments.
#
# To save computation time, the results are cached. If you want to re-run the
# benchmark, you can set the ``overwrite`` argument to ``True``.
#
# It is possible to indicate the folder to cache the results and the one to
# save the analysis & figures. By default, the results are saved in the
# ``results`` folder, and the analysis & figures are saved in the ``benchmark``
# folder.

dataset = Zhou2016()
dataset2 = BNCI2014_001()
dataset.subject_list = dataset.subject_list[:1]
dataset2.subject_list = dataset2.subject_list[:1]
datasets = [dataset, dataset2]

###############################################################################
# Configuring CodeCarbon Tracking
# --------------------------------
#
# The ``benchmark`` function supports CodeCarbon configuration through the
# ``codecarbon_config`` parameter. This allows fine-grained control over how
# emissions are tracked and reported.
#
# CodeCarbon provides many configuration options:
#
# **Output Options:**
#  - ``output_methods`` (list): Output methods, e.g. ['csv'] to save results to a CSV file
#  - ``log_level`` (str): Logging verbosity (default: 'error')
#  - ``output_dir`` (str): Directory for output files (default: '.')
#  - ``output_file`` (str): CSV filename (default: 'emissions.csv')
#
# **Tracking Options:**
#  - ``tracking_mode`` (str): 'machine' for system-wide, 'process' for isolated
#  - ``measure_power_secs`` (int): Power measurement interval in seconds
#  - ``experiment_name`` (str): Label for the experiment
#  - ``project_name`` (str): Project identifier
#
# **Hardware Options:**
#  - ``gpu_ids`` (str): Comma-separated GPU IDs to track
#  - ``force_cpu_power`` (float): Manual CPU power in watts
#  - ``force_ram_power`` (float): Manual RAM power in watts
#
# **API & Output Backends:**
#  - ``output_methods`` can also include 'api' to send data to the CodeCarbon API
#  - ``api_endpoint`` (str): Custom API endpoint
#  - 'prometheus' in ``output_methods`` pushes to Prometheus
#  - ``prometheus_url`` (str): Prometheus server address
#
# **Location & Electricity:**
#  - ``country_2letter_iso_code`` (str): Country code for carbon intensity
#  - ``electricitymaps_api_token`` (str): API token for real-time data
#  - ``pue`` (float): Power Usage Effectiveness of data center
#
# Example 1: Basic configuration with CSV output and verbose logging
# Note: Using 'process' tracking mode requires fewer system permissions than 'machine' mode
codecarbon_config = {
    "output_methods": ["csv"],
    "log_level": "error",
    "output_file": "emissions_results.csv",
    "experiment_name": "MOABB_Benchmark_LeftRightImagery",
    "tracking_mode": "process",  # Use process-level tracking to reduce permission requirements
}

results = benchmark(
    pipelines=str(pipeline_dir),
    evaluations=["WithinSession"],
    paradigms=["LeftRightImagery"],
    include_datasets=datasets,
    results="./results/",
    overwrite=False,
    plot=False,
    output="./benchmark/",
    codecarbon_config=codecarbon_config,
)

###############################################################################
# Benchmark prints a summary of the results. Detailed results are saved in a
# pandas dataframe, and can be used to generate figures. The analysis & figures
# are saved in the ``benchmark`` folder.
# MOABB records emissions in grams. The plots below use kilograms.
results["carbon_emission"] /= 1000
results.head()

order_list = ["CSP + SVM", "Tangent Space LR", "EN Grid", "CSP + LDA Grid"]

###############################################################################
# Comprehensive CodeCarbon Visualization Analysis
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The ``codecarbon_plot`` function provides multiple visualization modes to
# analyze emissions data from different perspectives. Each mode answers specific
# questions about the sustainability and efficiency of your pipelines.

###############################################################################
# Visualization Mode 1: Basic CO2 Emissions (Default)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# This shows the raw CO2 emissions per dataset and algorithm. It helps you
# understand which combinations of dataset and pipeline produce the most
# emissions.
#
# **What it shows:**
#  - X-axis: Different datasets used in benchmarking
#  - Y-axis: CO2 emissions in kg (log scale)
#  - Colors: Different pipeline algorithms
#
# **Best for:** Understanding overall emissions impact

fig1 = codecarbon_plot(results, order_list)

###############################################################################
# Visualization Mode 2: Energy Efficiency Analysis
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# This mode ranks the pipelines by mean ROC AUC divided by mean CO2
# emissions in kilograms.

fig2 = codecarbon_plot(results, order_list, include_efficiency=True)

###############################################################################
# Visualization Mode 3: Comparing performance and emissions
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The third panel shows mean score versus mean emissions. The final section
# below identifies the Pareto frontier of these points.

fig3 = codecarbon_plot(
    results, order_list, include_efficiency=True, include_power_vs_score=True
)

###############################################################################
# CodeCarbon Configuration Examples
# ----------------------------------
#
# Below are additional configuration examples for different use cases:
#
# **Example 2: Process-level tracking with custom tracking interval**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'tracking_mode': 'process',
#         'measure_power_secs': 30,
#         'output_methods': ['csv'],
#         'log_level': 'debug'
#     }
#
# **Example 3: GPU tracking with specific IDs**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'gpu_ids': '0,1,2',  # Track GPUs 0, 1, 2
#         'output_methods': ['csv'],
#         'experiment_name': 'multi_gpu_benchmark'
#     }
#
# **Example 4: Real-time carbon intensity data with Electricity Maps API**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'electricitymaps_api_token': 'your-token-here',
#         'country_2letter_iso_code': 'FR',
#         'output_methods': ['csv'],
#         'output_file': 'emissions_real_time.csv'
#     }
#
# **Example 5: API-based tracking and reporting**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'output_methods': ['api'],
#         'api_endpoint': 'https://api.codecarbon.io',
#         'api_key': 'your-api-key',
#         'project_name': 'MOABB_Project'
#     }
#
# **Example 6: Prometheus metrics export**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'output_methods': ['prometheus'],
#         'prometheus_url': 'http://localhost:9091',
#         'experiment_name': 'moabb_metrics'
#     }
#
# **Example 7: Custom data center with manual power specifications**
#
# .. code-block:: python
#
#     codecarbon_config = {
#         'force_cpu_power': 150.0,  # Watts
#         'force_ram_power': 20.0,   # Watts
#         'pue': 1.2,                # Data center PUE
#         'output_methods': ['csv']
#     }

###############################################################################
# Emissions Summary Report and Analysis
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Beyond visualizations, you can generate a detailed summary report using
# the ``emissions_summary`` function. This provides comprehensive metrics
# for data-driven decision making.

summary = emissions_summary(results, order_list=order_list)

###############################################################################
# Creating Summary Visualizations
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Instead of text summaries, we create comprehensive visualizations that
# show the relationships between ROC AUC, efficiency, and emissions.

fig_summary, axes = plt.subplots(2, 2, figsize=(14, 10))
fig_summary.suptitle(
    "Emissions Summary: ROC AUC, Efficiency, and Environmental Impact",
    fontsize=16,
    fontweight="bold",
)

# Plot 1: Pipeline Efficiency Rankings
ax1 = axes[0, 0]
summary_sorted = summary.sort_values("efficiency", ascending=True)
colors = plt.cm.RdYlGn(
    (summary_sorted["efficiency"] - summary_sorted["efficiency"].min())
    / (summary_sorted["efficiency"].max() - summary_sorted["efficiency"].min())
)
ax1.barh(range(len(summary_sorted)), summary_sorted["efficiency"], color=colors)
ax1.set_yticks(range(len(summary_sorted)))
ax1.set_yticklabels(summary_sorted.index)
ax1.set_xlabel("Efficiency (ROC AUC / kg CO2)")
ax1.set_title("Pipeline Efficiency Ranking\n(Higher is Better)")
ax1.grid(axis="x", alpha=0.3)

# Plot 2: Average Emissions Comparison
ax2 = axes[0, 1]
summary_sorted_emissions = summary.sort_values("avg_emissions", ascending=False)
colors_emissions = plt.cm.Blues(np.linspace(0.4, 1, len(summary_sorted_emissions)))
ax2.bar(
    range(len(summary_sorted_emissions)),
    summary_sorted_emissions["avg_emissions"],
    color=colors_emissions,
)
ax2.set_xticks(range(len(summary_sorted_emissions)))
ax2.set_xticklabels(summary_sorted_emissions.index, rotation=45, ha="right")
ax2.set_ylabel("Average CO2 Emissions (kg/eval)")
ax2.set_title("Carbon Footprint per Pipeline\n(Lower is Better)")
ax2.grid(axis="y", alpha=0.3)

# Plot 3: ROC AUC Distribution with Standard Deviation
ax3 = axes[1, 0]
summary_sorted_score = summary.sort_values("avg_score", ascending=False)
x_pos = np.arange(len(summary_sorted_score))
ax3.bar(
    x_pos,
    summary_sorted_score["avg_score"],
    yerr=summary_sorted_score["std_score"],
    capsize=5,
    color="steelblue",
    alpha=0.7,
)
ax3.set_xticks(x_pos)
ax3.set_xticklabels(summary_sorted_score.index, rotation=45, ha="right")
ax3.set_ylabel("Mean ROC AUC")
ax3.set_title("ROC AUC with Variability\n(Higher is Better)")
ax3.set_ylim([0, 1.0])
ax3.grid(axis="y", alpha=0.3)

# Plot 4: Total Emissions Summary
ax4 = axes[1, 1]
summary_sorted_total = summary.sort_values("total_emissions", ascending=False)
colors_total = plt.cm.Oranges(np.linspace(0.4, 1, len(summary_sorted_total)))
ax4.bar(
    range(len(summary_sorted_total)),
    summary_sorted_total["total_emissions"],
    color=colors_total,
)
ax4.set_xticks(range(len(summary_sorted_total)))
ax4.set_xticklabels(summary_sorted_total.index, rotation=45, ha="right")
ax4.set_ylabel("Total CO2 Emissions (kg)")
ax4.set_title("Total Carbon Footprint per Pipeline\n(Lower is Better)")
ax4.grid(axis="y", alpha=0.3)

plt.tight_layout()

###############################################################################
# Pareto Frontier for Decision Making
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# A pipeline is on the frontier if no other pipeline achieves a higher ROC AUC
# with the same or lower emissions, or the same ROC AUC with lower emissions.

fig_pareto, ax = plt.subplots(figsize=(10, 8))

# At each emissions level, keep the best score only if it improves on all
# scores at lower emissions. Grouping sorts the emissions in ascending order.
best_scores = summary.groupby("avg_emissions")["avg_score"].max().dropna()
previous_best = best_scores.cummax().shift(fill_value=-np.inf)
frontier = best_scores[best_scores > previous_best]

for pipeline, row in summary.iterrows():
    emissions, score = row["avg_emissions"], row["avg_score"]
    on_frontier = frontier.get(emissions) == score
    ax.scatter(
        emissions,
        score,
        s=300 if on_frontier else 200,
        color="darkgreen" if on_frontier else "gray",
        alpha=0.8,
    )
    ax.annotate(
        pipeline,
        (emissions, score),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=9,
    )

ax.plot(frontier.index, frontier.values, "g--", linewidth=2, label="Pareto Frontier")
ax.set_xlabel("Average CO2 Emissions (kg/eval)", fontsize=12)
ax.set_ylabel("Mean ROC AUC", fontsize=12)
ax.set_title("Pareto Frontier: ROC AUC vs Emissions", fontsize=14, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(loc="best")

###############################################################################
# The result expected will be the following image, but varying depending on the
# machine and the country used to run the example.
#
# .. image:: ../../images/example_codecarbon.png
#    :align: center
#    :alt: carbon_example
#
###############################################################################
