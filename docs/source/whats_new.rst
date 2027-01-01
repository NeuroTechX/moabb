.. meta::
   :description: Latest updates, enhancements, bug fixes, and API changes in MOABB releases. Changelog for the Mother of all BCI Benchmarks.
   :keywords: MOABB changelog, MOABB release notes, BCI benchmark updates, MOABB version history

.. _whats_new:

.. currentmodule:: moabb

What's new
==========

.. NOTE: there are 3 separate sections for changes, based on type:

- "Enhancements" for new features
- "Bugs" for bug fixes
- "API changes" for backward-incompatible changes

.. _current:

Version 1.9  (Source - GitHub)
------------------------------

Enhancements
~~~~~~~~~~~~
- Add 12 verified published and arXiv paper DOIs to dataset metadata (``BI2012``, ``BI2013a``, ``Cattan2019_VR``, ``Batista2022``, ``Daly2020``, ``Damm2026``, ``Farabbi2020``, ``Han2026``, ``Kodera2023``, ``Leelakittisin2025``, ``PardoGarcia2026``, ``Peters2026``) from the NEMAR/MOABB paper audit (by `Bruno Aristimunha`_).
- Add :class:`~moabb.datasets.Bondi2025` for three-class motor imagery during simultaneous EEG-fMRI. Each 3 s imagery trial contributes one event at its first pacing marker. The loader preserves the three runs per participant and excludes motor execution from the class labels (:gh:`1462`).
- Add :class:`~moabb.pipelines.classification.SSVEP_MsetCCA_R` to learn multiset SSVEP templates using stimulus harmonics.
- Measure first commands and unwanted selections during :ref:`continuous SSVEP replay <sphx_glr_auto_examples_advanced_examples_noplot_continuous_ssvep.py>`.
- Collect held-out labels or scores with trial metadata using :func:`moabb.evaluations.trial_predictions`.
- Allow :class:`~moabb.datasets.preprocessing.EuclideanAlignment` to whiten training trials separately by subject and use unlabeled target calibration trials for prediction in leave-one-subject-out evaluation (:gh:`1469` by `KrysT4L75`_).
- Add ``error_score`` to :func:`moabb.benchmark`: with a number such as ``numpy.nan``, a pipeline that fails in ``fit`` no longer stops the benchmark. :func:`moabb.analysis.meta_analysis.compute_dataset_statistics` leaves missing scores out, with a warning, instead of raising an error. See :ref:`the example <sphx_glr_auto_examples_how_to_benchmark_plot_failing_pipeline.py>` (:gh:`1465` by `Bruno Aristimunha`_).
- Add :class:`~moabb.pipelines.classification.SSVEP_MSI` for SSVEP frequency recognition using the multivariate synchronization index.
- Compare EEG and eye signals and measure the effect of :ref:`a damaged electrode <sphx_glr_auto_examples_advanced_examples_noplot_sensor_robustness.py>`.
- Compare fixed windows with two Bayesian stopping rules in :ref:`the optional PyntBCI example <sphx_glr_auto_examples_advanced_examples_noplot_pyntbci.py>`.
- Add :class:`moabb.datasets.Sun2026`, four-class motor imagery of 14 participants in a simulated hospital ward and a laboratory (Graz task of OpenNeuro ``ds007221``), with the amplitude of the released files corrected by 1e6 (:gh:`1462` by `Cemil Aydın`_).
- Add ``on_few_trials="clip"`` to :class:`~moabb.evaluations.splitters.LearningCurveSplitter`: a ``per_class`` size above a session's smallest class is lowered to it instead of raising, and learning-curve results gain a ``data_size_value`` column with the requested size, which ``plot_critical_difference`` compares (:gh:`1371` by `Bhargav Kowshik`_).
- Measure cell accuracy across repetitions in :ref:`the P300 speller example <sphx_glr_auto_examples_advanced_examples_noplot_speller.py>`.
- Measure transfer accuracy and inference energy in :ref:`the Braindecode CBraMod example <sphx_glr_auto_examples_advanced_examples_noplot_foundation_transfer.py>`.
- Measure zero-calibration transfer accuracy, latency, and inference energy against a Riemannian baseline in :ref:`the Braindecode CBraMod example <sphx_glr_auto_examples_advanced_examples_noplot_foundation_transfer.py>` (:gh:`1507` by `Bruno Aristimunha`_).
- Add :class:`~moabb.pipelines.classification.SSVEP_ttCCA` for cross-subject SSVEP transfer with equal weight per training subject.
- Add ``Average`` and ``Mean rank`` columns to the tables of the benchmark results page (:doc:`paper_results`): the mean of a pipeline's scores over the datasets of the table, each dataset counting once, and its mean rank across them. The tables now open sorted by ``Average`` (:gh:`1481` by `Bhargav Kowshik`_).
- Compare LST, similarity-constrained TRCA and MOABB classifiers at :ref:`matched calibration budgets <sphx_glr_auto_examples_advanced_examples_noplot_ssvep_calibration.py>`.
- Show how to compare source-only learning with unlabeled calibration on a separate target run in :ref:`the SKADA example <sphx_glr_auto_examples_advanced_examples_noplot_skada_transfer.py>`.
- Show how to compare source-only learning with labeled and unlabeled calibration on a separate target run in :ref:`the SKADA example <sphx_glr_auto_examples_advanced_examples_noplot_skada_transfer.py>`.
- Check for duplicate EEG and compare event timing across providers in :ref:`the recording audit <sphx_glr_auto_examples_advanced_examples_noplot_recording_integrity.py>`.
- Add optional filter-bank scoring to :class:`~moabb.pipelines.classification.SSVEP_CCA`. Set ``n_fbands`` to combine raw canonical correlations across sub-bands before normalization. This new parameter changes the cache key even for plain CCA, so the first run recomputes scores (:gh:`1493` by `Bruno Aristimunha`_).
- Defer loading samples in :class:`~moabb.datasets.base.BaseBIDSDataset` until processing needs them. To preload recordings in :class:`~moabb.datasets.base.LocalBIDSDataset`, pass ``read_extra_params={"preload": True}`` (:gh:`727` by `KrysT4L75`_).

Bugs
~~~~
- Name the channels of :class:`moabb.datasets.Jia2019` (all 63, was ``Ch1`` to ``Ch63``) and nine of the 16 channels of :class:`moabb.datasets.Shin2022`, including C3, Cz and C4, and attach their positions. The names are inferred from the recordings and headers; the class notes give the evidence. Code that selects the old names must be updated, and cached copies keep them until they are rebuilt (by `Bruno Aristimunha`_).
- Stop loading session 5 of subject 18 in :class:`moabb.datasets.Lee2021Mobile_SSVEP`. The published file is a copy of subject 5's, so the same recording was in two subjects. Recompute scores that include subject 18 (by `Bruno Aristimunha`_).
- Require NEMAR release ``v2.0.0`` for :class:`moabb.datasets.Kalunga2016`. The published ``v1.0.3`` repeats subject 3's first run as subject 7's and stores EEG at 1000 times its amplitude. Until ``v2.0.0`` is published, the ``auto`` provider loads the corrected Zenodo files and ``nemar`` raises an error (by `Bruno Aristimunha`_).
- Update :class:`moabb.datasets.Kalunga2016` to Zenodo version 2.0.0 (``10.5281/zenodo.25754646``) and updated NEMAR ``nm000123``: restore ``subject03_run1_raw.fif`` (attributed to subject 3 by recording date) and load runs 2 and 3 for subject 7 (by `Bruno Aristimunha`_).
- Fix nine wrong ``associated_paper_doi`` links (studies B, L, N, O, P, Q, R, S1, S2) and add two missing DOIs (studies G, M) in :mod:`moabb.datasets.mainsah2025` to match the PhysioNet ``bigp3bci`` references (reported by Arnaud Delorme, by `Bruno Aristimunha`_).
- Fix evaluations reusing scores after a change to the scorer, random seed, cross-validation settings, selected sessions, cross-subject cohort or mode, metadata requests, filter bank or the search grid. Callable scorers are recomputed because their behavior can change under the same name. Existing scores without these settings stay on disk and are recomputed on first use (:gh:`1458`).
- Fix :class:`~moabb.pipelines.classification.SSVEP_TRCA_R` learning from the residual after removing the reference harmonics. It now maximizes power in the reference subspace. Refit saved models and recompute cached TRCA-R results.
- Report filtering errors on short SSVEP trials. Previously the filter bank silently passed zeros or unfiltered data to the classifier. Recompute affected scores (by `Bruno Aristimunha`_).
- Report SSVEP filter errors and nonfinite output. Previously the filter bank could pass zeros, NaNs or unfiltered data to the classifier. Recompute affected scores (by `Bruno Aristimunha`_).
- Fix ``error_score`` being ignored when a pipeline fails during fitting: the error always stopped the whole evaluation, now the fold gets ``error_score`` and the error is logged, as documented (:gh:`1463` by `Ranjan Sharma`_).
- Fix :class:`moabb.datasets.compound_dataset.CompoundDataset` bypassing the selected NEMAR BIDS provider and downloading the same data again from the upstream host.
- Fix :class:`moabb.evaluations.CrossSessionEvaluation` and :class:`moabb.evaluations.CrossSubjectEvaluation` leaving the ``score_<metric>`` columns at ``NaN`` when a fold cannot be scored and the paradigm has several scorers: ``error_score`` is now assigned to every metric, as it already was to ``score`` and as the within-session and within-subject evaluations do (:gh:`1459` by `Egbertjing`_).
- Keep stimulation frequencies in the Kalunga2016 examples. CCA and eCCA now reject encoded classes when event names are nonnumeric or merely repeat trigger codes. Use ``freq_map`` or preserve frequency labels with ``return_epochs=True, mne_labels=True`` and recompute affected scores.
- Fix :class:`moabb.pipelines.classification.SSVEP_TDCA` ignoring the noise covariance of real EEG: the regularization of the within-class scatter was the fixed value ``1e-6``, but the evaluations pass epochs in volts, where the whole scatter can be smaller. It is now relative to the power of the trials, so predictions no longer depend on the unit. Accuracy on 1 s trials of :class:`moabb.datasets.Nakanishi2015` changes from 0.29 to 0.86 for subject 2: delete cached TDCA results and re-run (:gh:`1456` by `Sinhal Joshi`_).
- Fix adding results to an existing file when the extra columns have changed: values were stored by position, so they could land under another column's name; they are now matched by name (:gh:`1371` by `Bhargav Kowshik`_).
- Fix evaluations removing incompatible datasets from the ``datasets`` list passed by the caller, so that a second evaluation given the same list skipped them, and adding their own columns to the caller's ``additional_columns`` list (:gh:`1457` by `Aditya Kumar`_).
- Fix the fold average of :class:`moabb.evaluations.WithinSessionEvaluation` and :class:`moabb.evaluations.WithinSubjectEvaluation` replacing a metric that is ``NaN`` on a fold (e.g. ROC AUC on a single-class test fold) with the first metric's score when the paradigm has several scorers; the fold is now left out of that metric's average (:gh:`1460` by `Ranjan Sharma`_).
- Count a shared fit once in ``emissions_summary``, preserve missing measurements and show pipelines side by side in ``codecarbon_plot``. Recompute cached within-subject results to share each fold’s emissions across its sessions.
- Fix ``moabb.analysis.plotting.codecarbon_plot`` leaving the accuracy vs emissions subplot empty when ``include_power_vs_score=True`` is passed without ``include_efficiency`` (:gh:`1449`).
- Update the CodeCarbon example to use the current motor imagery pipelines from any working directory and plot the Pareto frontier of ROC AUC versus emissions in kilograms (:gh:`1485`).
- Fix the per-subject figure of ``moabb.analysis.neural_signatures.generate_neural_signature`` being empty for cognitive datasets: it looked up PSD data while cognitive signatures store ERD/ERS time-frequency data, as motor imagery does (:gh:`1451`).
- Correct the author list, year and links for the :doc:`MOABB benchmark paper <cite>`.
- Fix ``moabb.analysis.plotting.dataset_bubble_plot`` raising ``IndexError`` when ``alphas`` has fewer than five values: the bubbles clamp the session count to the length of ``alphas``, the session legend now does the same (:gh:`1461`).
- Fix CCA scores changing when a redundant EEG channel precedes an independent one. Recompute cached SSVEP scores for rank-deficient data.
- Exclude the identical first run of subjects 3 and 7 from :class:`moabb.datasets.Kalunga2016` on both providers. The dataset code changes to ``Kalunga-clean2016`` to avoid reusing old caches. Rebuild custom compound caches or change their code. Source files stay available through ``data_path``.
- Fix :class:`moabb.pipelines.classification.SSVEP_TRCA` (``method="original"``), :class:`moabb.pipelines.classification.SSVEP_TRCA_R` and :class:`moabb.pipelines.classification.SSVEP_SSCOR` choosing filters without signal when channels are linearly dependent: one flat channel brought the accuracy down to chance, and an average reference lowered that of the TRCA classifiers. They also work with a single channel now. Delete cached results computed on such data and re-run (:gh:`1467` by `Sinhal Joshi`_).
- Correct swapped hand labels and up/down targets in :class:`moabb.datasets.Forenzo2023`, ignore missing targets and separate task caches (:gh:`1475` by `Cemil Aydın`_).
- Fix :class:`moabb.paradigms.MotorImagery` accepting datasets that have none of the requested ``events`` when ``n_classes`` is not given: loading such a dataset failed and stopped the whole evaluation, now it is left out with a warning (:gh:`1470`).
- Fix the ``-v``/``--verbose`` and ``-d``/``--debug`` flags of the ``moabb`` command having no effect: they now set the log level to ``INFO`` and ``DEBUG`` (:gh:`1471` by `Junye Fang`_).
- Fix fixed-interval windows losing a sample when ``length``, ``stride``, ``start_offset`` or ``stop_offset`` times the sampling rate falls just below a whole number in floating point (e.g. a stride of 2.3 s at 100 Hz): they are now rounded to the nearest sample (:gh:`1472`).
- Fix :class:`moabb.datasets.Ma2022` returning overlapping recordings as independent sessions. The default excludes both sessions when the subject is uncertain and keeps one copy within a subject. The metadata now reports 91 to 494 trials per subject. The generated summary counts 10,408 retained trials across 109 sessions and 25 subjects. The new dataset code ``Ma-edf-clean2022`` separates these scores from the full release. All 125 EDFs remain available via ``data_path`` (:gh:`1473` by `Cemil Aydın`_).
- Keep trial onsets, metadata and artifact markers aligned after cropping recordings without a measurement date. A shifted bad segment could leave a contaminated trial in the epochs (:gh:`1510`).
- Clarify why the :ref:`Euclidean Alignment example <sphx_glr_auto_examples_advanced_examples_plot_euclidean_alignment.py>` fits one whitener per subject and how this differs from fitting a single whitener on pooled training trials (:gh:`1469`).
- Fix :class:`moabb.pipelines.csp.TRCSP` returning one filter too few for odd ``nfilter``, including no features for ``nfilter=1``. The extra filter comes from the class with the larger next eigenvalue. Rerun cached results for odd filter counts with ``overwrite=True`` (:gh:`1468`).
- Clarify how to score the BEETL final phase without dropping the training trials for the merged class in :class:`moabb.datasets.Beetl2021_A` and :class:`moabb.datasets.Beetl2021_B` (:gh:`1489`).
- Fix :class:`moabb.pipelines.classification.SSVEP_eCCA` applying the spatial filter of the class templates to the wrong scale: it was computed on standardized channels but applied to the raw ones, so it was not the CCA filter when channels differ in amplitude. Scores change: delete cached eCCA results and re-run (:gh:`1486` by `Egbertjing`_).
- Fix ``match_all(channel_merge_strategy="union")`` returning the first channels of the recording, which can include the stim channel, instead of the requested ones. When the recording has a montage, the missing channels now get their position from the ``colin27_1005`` template so that they are interpolated. A missing channel whose name is not in that template, such as ``EOG1``, has no position and is returned as NaN.

Code health
~~~~~~~~~~~
- Fix ``test_within_session_evaluation_save_model`` looking in the within-session folder for every evaluation, so it could not notice model saving breaking for the within-subject, cross-session and cross-subject ones (:gh:`1454` by `Bhargav Kowshik`_).

API changes
~~~~~~~~~~~
- Remove the dataset names deprecated since 1.0 and due for removal in 1.1: ``BNCI2014001``, ``BNCI2014002``, ``BNCI2014004``, ``BNCI2014008``, ``BNCI2014009``, ``BNCI2015001``, ``BNCI2015003`` and ``BNCI2015004``. Use the names with an underscore, such as :class:`moabb.datasets.BNCI2014_001` (:gh:`1466` by `Atomic00725`_).

Version 1.8.1 (2026-12-20)
--------------------------

Enhancements
~~~~~~~~~~~~
- Enable ``nemar_use_bids = True`` (with surgical ``nemar_bids_filters``, license/drift/subject-10 guards, and non-default constructor-flag fallbacks) on 35 additional live-verified NEMAR v2 classes across 34 updated deposits (:class:`~moabb.datasets.Cattan2019_VR`, :class:`~moabb.datasets.Kaya2018`, :class:`~moabb.datasets.Kueper2024`, :class:`~moabb.datasets.Lee2021Mobile_ERP`, :class:`~moabb.datasets.Mainsah2025_A` through :class:`~moabb.datasets.Mainsah2025_S2` including :class:`~moabb.datasets.Mainsah2025_C_ErrP`, :class:`~moabb.datasets.Nakanishi2015`, :class:`~moabb.datasets.NeuroTUMBCI2025`, :class:`~moabb.datasets.RomaniBF2025ERP`, :class:`~moabb.datasets.Schrag2026Pediatric`, :class:`~moabb.datasets.Shin2017A`, :class:`~moabb.datasets.Shin2017B`, :class:`~moabb.datasets.Sosulski2019`, :class:`~moabb.datasets.Thielen2015`, :class:`~moabb.datasets.Thielen2021`, and :class:`~moabb.datasets.Yang2025`), bringing ``nemar_use_bids = True`` to 77 datasets (87 / 209 BIDS-backed datasets total including the 10 native :class:`~moabb.datasets.base.BaseBIDSDataset` classes) (:gh:`1443`, :gh:`1444`, :gh:`1445`, :gh:`1446`, :gh:`1447`, :gh:`1448` by `Bruno Aristimunha`_).

Bugs
~~~~
- Handle concurrent ``FileExistsError`` and ``shutil.SameFileError`` races in :func:`~moabb.datasets.download.seed_loader_cache` when parallel workers populate a shared destination cache (by `Bruno Aristimunha`_).

Version 1.8.0 (2026-12-19)
--------------------------

Enhancements
~~~~~~~~~~~~
- Default :meth:`~moabb.datasets.base.BaseDataset.convert_to_bids` (``_BIDSInterfaceRawEDFNoDesc``) to lossless IEEE-754 float32 ``format="BrainVision"`` (avoiding 16-bit EDF quantization and 1-second EDF/BDF record padding), keep :class:`~moabb.datasets.bids_interface.BIDSInterfaceRawEDF` on ``"EDF"`` for cache compatibility, update :class:`~moabb.datasets.BI2012` to declare ``nemar_bids_filters`` for ``training``/``online`` acquisitions, switch ``_Dreyer2023Base.nemar_subject_template`` to ``"{subject}"`` with zero-padded ``sourcedata/`` aliasing, and enable ``nemar_use_bids = True`` (with constructor-flag guards for non-default options) on 29 additional live-verified NEMAR v2 deposits (:class:`~moabb.datasets.AguileraRodriguez2025`, :class:`~moabb.datasets.BI2012`, :class:`~moabb.datasets.BNCI2014_002`, :class:`~moabb.datasets.BNCI2019_001`, :class:`~moabb.datasets.BNCI2020_002`, :class:`~moabb.datasets.BNCI2022_001`, :class:`~moabb.datasets.CastillosBurstVEP40`, :class:`~moabb.datasets.CastillosBurstVEP100`, :class:`~moabb.datasets.CastillosCVEP40`, :class:`~moabb.datasets.CastillosCVEP100`, :class:`~moabb.datasets.Cattan2019_PHMD`, :class:`~moabb.datasets.Chen2017SingleFlicker`, :class:`~moabb.datasets.Dreyer2023`, :class:`~moabb.datasets.Dreyer2023A`, :class:`~moabb.datasets.Dreyer2023B`, :class:`~moabb.datasets.Dreyer2023C`, :class:`~moabb.datasets.Farabbi2020`, :class:`~moabb.datasets.Gao2026`, :class:`~moabb.datasets.Jia2019`, :class:`~moabb.datasets.Lee2024_EL`, :class:`~moabb.datasets.Liu2024`, :class:`~moabb.datasets.Nguyen2017_L`, :class:`~moabb.datasets.Nguyen2017_SL`, :class:`~moabb.datasets.Perdikis2018`, :class:`~moabb.datasets.Rodrigues2017`, :class:`~moabb.datasets.Shin2022`, :class:`~moabb.datasets.Speier2017`, :class:`~moabb.datasets.WRCC2023_MI_C`, and :class:`~moabb.datasets.Wang2016`), bringing the total to 42 verified datasets (by `Bruno Aristimunha`_).
- Add opt-in ``nemar_use_bids = True`` routing on :class:`~moabb.datasets.base.BaseDataset` so verified equivalent NEMAR deposits are fetched and loaded directly from raw BIDS (``scope="raw"``) with automatic fallback to the dataset's own downloader when ``MOABB_DOWNLOAD_PROVIDER="upstream"`` or on :class:`~moabb.datasets.download.NemarDownloadError` in ``"auto"`` mode, and enable it on 13 verified datasets (:class:`~moabb.datasets.Dong2023`, :class:`~moabb.datasets.Han2024Fatigue` preserving its ``#1184`` warning, :class:`~moabb.datasets.Kalunga2016`, :class:`~moabb.datasets.Kim2025BetaRange`, :class:`~moabb.datasets.Liu2020BETA`, :class:`~moabb.datasets.Liu2022EldBETA`, :class:`~moabb.datasets.MAMEM1`, :class:`~moabb.datasets.MAMEM2`, :class:`~moabb.datasets.MAMEM3`, :class:`~moabb.datasets.Wang2021Combined`, :class:`~moabb.datasets.Chang2025`, :class:`~moabb.datasets.Schirrmeister2017`, and :class:`~moabb.datasets.Weibo2014`) following a full 209-dataset BIDS vs. ``sourcedata`` equivalence audit (by `Bruno Aristimunha`_).
- Speed up warm dataset loading, binary readers, and paradigm preprocessing: skip redundant SHA-256 hashing on warm cache hits in :func:`~moabb.datasets.download.data_dl` when ``known_hash is None`` and cache ``get_user_agent``; vectorize BCI2000 ``.dat`` decoding (``moabb.datasets._bci2000`` for :class:`moabb.datasets.Tavakolan2017`, :class:`moabb.datasets.Zhang2017`, and :class:`moabb.datasets.Shin2022`, plus :class:`moabb.datasets.Speier2017`) and ``bson_loader`` arrays; hoist ``event_desc`` and vectorize extra-sample mapping in :class:`~moabb.datasets.preprocessing.SetRawAnnotations`; and expand shared-``Raw`` handling in :meth:`moabb.paradigms.base.BaseProcessing.get_data` with stim-channel annotation bypass, zero-copy ``Epochs.get_data(copy=False)`` scaling, and streamed 4D FilterBank assembly while keeping ``get_pipeline_digest`` hashes unchanged (:gh:`1441` by `Bruno Aristimunha`_).
- Enable BigP3BCI (:class:`~moabb.datasets.mainsah2025.Mainsah2025` copy-spelling-with-feedback subclasses ``Mainsah2025_A``..``Mainsah2025_O``, ``Mainsah2025_R``, ``Mainsah2025_S1``, ``Mainsah2025_S2``; ``Mainsah2025_P`` free-spelling without ``CurrentTarget`` and ``Mainsah2025_Q`` without presented feedback raise ``ValueError``) for :class:`~moabb.paradigms.CognitiveTask` (``paradigm="cognitive"``) using Level-2 BCI feedback channels (``DisplayResults``, ``CurrentTarget``, ``SelectedTarget``, ``FakeFeedback`` -> ``{"error": 2, "correct": 1}``), expose :class:`moabb.datasets.Mainsah2025_C_ErrP` for automatic cognitive-task discovery, and fix ``Mainsah2025._manifest_from_store`` skipping pre-scrub SHA-256 verification on ``privacy_correction`` NEMAR deposits so all 20 studies resolve from NEMAR without fetching ``SHA256SUMS.txt`` from PhysioNet (by `Bruno Aristimunha`_).
- Add ``split_by_condition=True`` option to :class:`moabb.datasets.Brandl2020`: keeping ``True`` preserves the six per-condition feedback runs, while ``split_by_condition=False`` returns the feedback recording as one continuous ``"1feedback"`` run so interleaved distraction blocks stay in their chronological acquisition order (by `Bruno Aristimunha`_).
- Align Code of Conduct and contributor-guide links with ``develop`` and make pull-request target instructions consistent (:gh:`1395`).
- Link `SPD Learn <https://spdlearn.org/>`__ from the pip install page for Riemannian deep learning pipelines on covariance matrices (:gh:`1411` by `Bruno Aristimunha`_).
- Speed up :class:`moabb.pipelines.classification.SSVEP_TDCA` training by accumulating the channel scatter matrix one trial at a time.
- Load :func:`moabb.benchmark` lazily on first use, so plain ``import moabb`` no longer imports the ``moabb.benchmark`` module (by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.Dzianok2022`, the 3-stimulus visual oddball of the Nencki-Symfonia dataset (OpenNeuro ds004621, CC0): 42 healthy adults, 127-channel actiCHamp EEG at 1000 Hz, 659-775 recorded stimuli per subject (nominal protocol: 660); targets are ``Target``, standards and distractors are ``NonTarget``. Only the oddball recordings (about 700 MB per subject) are downloaded.
- Reuse scikit-learn's estimator representation when building a saved-score key. Existing HDF5 keys remain readable, and each call still checks the current pipeline parameters.
- Limit partial evaluation cache reads to the selected dataset and check current classifier parameters on each evaluation call. Concurrent first-time evaluations preserve scores already written to the same file. CSV-only benchmark reports skip plotting imports and plot-specific statistics. Exact permutation tests return the existing tie correction directly when all paired differences are zero. Reports batch Wilcoxon comparisons with the same zero and tied-rank patterns.
- Speed up fitting :class:`~moabb.pipelines.classification.SSVEP_TRCA` with ``method="original"`` and the ``lwf`` or ``oas`` covariance estimator by computing trial-pair covariance products with matrix multiplication. The ``lwf`` calculation also sums channel powers before forming trial pairs, reducing temporary memory use.
- Generate dataset summary rows and tables dynamically from class ``METADATA`` (:class:`~moabb.datasets.metadata.schema.DatasetMetadata` + constructor attributes) and BIDS events/sidecars (``*_events.tsv``, ``*_channels.tsv``, ``*_eeg.json``, ``participants.tsv``) via :func:`~moabb.datasets.base.summary_row_from_metadata`, :func:`~moabb.datasets.base.summary_row_from_bids`, :func:`~moabb.datasets.base.build_summary_row`, :func:`~moabb.datasets.base.generate_summary_table`, and ``get_summary_table(..., from_metadata=True)``. :class:`~moabb.datasets.base.MetaclassDataset` now synthesizes ``_summary_table`` and the ``Dataset summary`` docstring admonition from ``METADATA`` when a dataset is not listed in ``summary_*.csv``, and :class:`~moabb.datasets.base.LocalBIDSDataset` populates ``_summary_table`` from its BIDS root (:gh:`1355`, :gh:`1356` by `Bruno Aristimunha`_).
- Scan each result label column once when printing the benchmark summary across datasets, pipelines and evaluations.
- Speed up package imports, ``dataset_list`` construction, ``DATASET_METADATA_CATALOG`` lookups, dataset preprocessing, paradigms, evaluations, splitters, pipelines, and analysis/plotting across the library: PEP 562 ``__getattr__`` lazy loading across :mod:`moabb`, :mod:`moabb.datasets`, :mod:`moabb.paradigms`, :mod:`moabb.evaluations`, :mod:`moabb.pipelines`, and :mod:`moabb.analysis`; per-dataset lazy resolution in ``DATASET_METADATA_CATALOG``; cached ``mne.Info`` and contiguous array construction in :class:`~moabb.datasets.fake.FakeDataset` and :func:`~moabb.datasets.utils.build_raw_from_epochs`; fast-path stimulus channel discovery and vectorized sliding-window event generation in :mod:`moabb.datasets.preprocessing`; cached BIDS root/descriptor properties and fast cache-miss checks in :mod:`moabb.datasets.bids_interface`; shared-``Raw`` multi-band filtering and ``np.repeat`` metadata assembly in :meth:`moabb.paradigms.base.BaseProcessing.get_data`; direct trialwise leave-one-out scoring, precomputed metadata routing, vectorized splitter group indexing, and fast fold aggregation in :mod:`moabb.evaluations`; cached Chebyshev filter-bank design, vectorized 3D ``sosfiltfilt`` filtering, shared-QR CCA/itCCA/MsetCCA/eCCA scoring, vectorized TRCA/TRCA-R/SSCOR/TDCA covariance and shrinkage estimation, and faster :class:`~moabb.pipelines.csp.TRCSP` and :class:`~moabb.pipelines.features.StandardScaler_Epoch` in :mod:`moabb.pipelines`; and vectorized permutation/Wilcoxon/effect-size meta-analysis, cached pipeline digests, batched HDF5 reads/writes in :class:`~moabb.analysis.results.Results`, and precomputed ``@verbose`` argument binding in :mod:`moabb.utils` (:gh:`1153`, :gh:`1345`, :gh:`1351`, :gh:`1352` by `Bruno Aristimunha`_).
- Speed up cached evaluations and :meth:`moabb.analysis.results.Results.to_dataframe` by assembling matching HDF5 score groups into one DataFrame for exports of up to 8,192 rows.
- Update :class:`moabb.datasets.Kueper2024` to version 2 of the release (Zenodo 17940098): six more subjects (9-14) from a second study, unilateral movements only; the EEG files of subjects 1-8 are unchanged. Add a ``rest`` class placed 3 s before each correct movement onset whose preceding rest lasted at least 5 s, so all 14 subjects can be evaluated with ``unilateral`` versus ``rest``. The second study has no motion-tracking marker, so its movement onset is the release of the right hand switch, which follows the motion-tracking onset by a median of 54 ms in the first study. Mark the dataset as movement execution (``detected_paradigm="motor_execution"``) and describe the trial protocol as the authors do: a rest of at least 5 s, the movement onset at 0 s, then self-paced execution (:gh:`1333` reported by `Niklas Kueper`_, fixed by `Bruno Aristimunha`_).
- Reduce peak memory when computing exact and randomized permutation p-values in benchmark reports by counting sign permutations in batches.
- Add the tutorial :ref:`sphx_glr_auto_examples_how_to_benchmark_plot_cross_system_transfer_maskedmean.py`: cross-system transfer with a minimum distance to masked Riemannian mean, on datasets recorded with different montages and sampling rates, pooled in a :class:`~moabb.datasets.compound_dataset.CompoundDataset` and evaluated with :class:`~moabb.evaluations.CrossSubjectEvaluation` (``cv_class=LeaveOneGroupOut, groups="device"``). To support it, the evaluations route any metadata column of the training trials (``device``, ``dataset``, ``subject``...) to the pipeline steps that request it with scikit-learn metadata routing (``set_fit_request(device=True)``), and :class:`~moabb.datasets.fake.FakeDataset` takes a ``device`` (:gh:`1305` by `Quentin Barthelemy`_).
- The metadata returned by :meth:`moabb.paradigms.base.BaseParadigm.get_data` has two new columns: ``dataset``, the code of the dataset each trial comes from (for a :class:`~moabb.datasets.compound_dataset.CompoundDataset`, the dataset the subject comes from), and ``device``, the recording device. ``device`` is the canonical name of ``METADATA.acquisition.hardware`` given by :func:`moabb.datasets.metadata.devices.canonical_device` (the 107 free-text descriptions map to 30 devices, e.g. every spelling of the g.tec g.USBamp; ``"unknown"`` when the dataset gives none); :class:`moabb.datasets.Peters2026` returns the DSI-24 or DSI-Flex of each visit. ``CrossSubjectEvaluation(cv_class=LeaveOneGroupOut, groups="dataset")`` holds out one dataset at a time and ``groups="device"`` one device at a time, and :class:`~moabb.evaluations.CrossDatasetSplitter` works on paradigm output (:gh:`1328` by `Bruno Aristimunha`_).
- :meth:`moabb.paradigms.base.BaseParadigm.get_data` no longer fails when the recordings it stacks have different channels or numbers of samples, e.g. datasets with different montages or sampling rates pooled in a :class:`~moabb.datasets.compound_dataset.CompoundDataset`: it returns a nested object array of shape ``(n_trials,)`` holding each trial's ``(n_channels, n_times)`` array, and the evaluations accept it, so leave-one-dataset-out runs with :class:`~moabb.evaluations.CrossSubjectEvaluation` and ``cv_class=LeaveOneGroupOut``. Recordings of one shape still give a regular array; ``return_epochs=True`` raises a clear error for such recordings, as ``mne.Epochs`` cannot hold them (:gh:`1327` by `Bruno Aristimunha`_).
- Add opt-in ``PurgedEpochKFold`` for chronological within-recording ERP folds with exact half-open raw-window purging. Pass sample timing and recording identity explicitly as integer-backed ``groups``; evaluation and preprocessing defaults remain unchanged. Continuous-recording filtering can still leak across folds (:gh:`280`, :gh:`1329` by `lindicaphxag-tech`_).
- Versioned documentation: release tags (``v*``) deploy the "stable" docs to https://moabb.neurotechx.com/docs/ and ``develop`` deploys the "dev" docs to https://moabb.neurotechx.com/dev/, so the default documentation matches the PyPI release; a version switcher in the navbar (``_static/versions.json``) moves between them (:gh:`445`, :gh:`983` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.PerezBlanco2026`, :class:`moabb.datasets.Wang2026` and :class:`moabb.datasets.Han2026` read from NEMAR: PerezBlanco2026 and Wang2026 take the subject's original files from the published deposits ``nm000304`` and ``nm000335`` (``nemar_seed_cache``; Wang2026 declares the deposit's ``sub-<id>`` subject labels), and Han2026 reads NEMAR's raw import of OpenNeuro ds007327 (``on007327``) before OpenNeuro. The private deposits of Brodu2012 (``nm000366``), Lenaig2026 (``nm000333``), MartinezPeon2025 (``nm000332``), MIBMPI2024 (``nm000331``) and MIND2026 (``nm000337``) get their ``nemar_id`` once published (:gh:`1318` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Tavakolan2017`, :class:`moabb.datasets.Liu2025`, :class:`moabb.datasets.Zhou2020` and :class:`moabb.datasets.Wu2020` take the extracted per-subject tree from the NEMAR store (``fill_tree_from_store``) before downloading the per-subject ZIP, so a subject already mirrored in a deposit loads with no upstream request (:gh:`1313` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Chang2025` passes ``fname="MNE-chang2025-data/files/<id>"`` to ``data_dl`` so the NEMAR store lookup matches the deposit's extra ``MNE-chang2025-data/`` prefix instead of downloading the 3.6 GB figshare ZIP (:gh:`1314` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.BI2013a` places the extracted runs the NEMAR deposit keeps (``subject_NN/Session*/`` + ``meta.yml``) via ``fill_tree_from_store`` before asking for the per-session ZIPs, so a mirrored subject loads with no upstream request (:gh:`1315` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Mainsah2025` subclasses build their EDF file list from the active NEMAR store's ``sourcedata_provenance.json`` (verifying each file against its recorded SHA-256, the same hash ``SHA256SUMS.txt`` lists) when the store holds them, so no ``SHA256SUMS.txt`` request to PhysioNet is made on a store-backed load (:gh:`1316` by `Bruno Aristimunha`_).
- The four Castillos2023 classes take the shared ``4Class-CVEP/`` tree from the NEMAR store (``fill_tree_from_store``) before downloading the shared 0.6 GB ZIP, which is now fetched at most once into the shared cache folder instead of once per class (:gh:`1317` by `Bruno Aristimunha`_).
- Rename :class:`moabb.datasets.Lenaig2026` to :class:`moabb.datasets.Gueho2026` (the class used the first author's given name; Crossref 10.1109/BCI69045.2026.11435072 lists Guého, Lénaïg as first author). ``Lenaig2026`` stays as a deprecated alias until 1.9, ``code`` is unchanged so caches/results/NEMAR paths stay valid, and the renamed pair no longer triggers the ``is_abbrev`` warning. Also fix dataset metadata/docstrings found by the W42 class-name audit: PerezBlanco2026 reference [1] title/authors, BNCI2025_002 first author (Kobler), Daly2020 year (2020), Hinss2021 data URL (Zenodo 5055046, the record the loader downloads), Han2026 record title, ErpCore2021_* METADATA (doi/year 2021), and the Ofner2017 'ataset' typo (:gh:`1318` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Chen2017SingleFlicker`, :class:`moabb.datasets.EPFLP300`, :class:`moabb.datasets.Nguyen2017_V`, :class:`moabb.datasets.Vagaja2023`, :class:`moabb.datasets.Jeong2020`, :class:`moabb.datasets.Stieger2021`, :class:`moabb.datasets.Yi2025`, :class:`moabb.datasets.Yang2025`, :class:`moabb.datasets.Schrag2026Pediatric` and :class:`moabb.datasets.Brandl2020` seed their loader cache from their NEMAR deposits (``nemar_seed_cache``), so a subject mirrored in a deposit loads with no upstream request; EPFLP300 and Schrag2026Pediatric check the seeded tree before downloading their per-subject ZIP, Stieger2021 returns locally seeded session files without listing Figshare, and GuttmannFlury2025 also accepts the double-nested ``S05/S05/...`` tree its deposit holds for subjects 5 and 9 (by `Bruno Aristimunha`_).
- Add ``n_jobs_data`` to all evaluations (default ``1``, unchanged behavior): it is forwarded as ``n_jobs`` to :meth:`~moabb.paradigms.base.BaseParadigm.get_data`, so subjects are loaded in parallel. :meth:`moabb.datasets.base.BaseDataset.get_data` already supported ``n_jobs`` but evaluations never passed it, so loading was always sequential; this matters when reads are latency-bound, e.g. raw EDF files on a network filesystem (:gh:`1250` by `Bruno Aristimunha`_).
- Reuse each training epoch's OAS covariance across the inner folds and candidates of common CSP and tangent-space grid searches. Learned transforms and classifier selection run on their original training splits.
- Install a ``moabb`` console script (``[project.scripts] moabb = "moabb.run:main"``), so benchmarks run with ``moabb --pipelines=./pipelines/ --evaluations WithinSession`` instead of ``python -m moabb.run ...``; the command-line logic of :mod:`moabb.run` moved into a reusable ``main(argv=None)`` (:gh:`175` by `Bruno Aristimunha`_).
- Test MOABB on free-threaded CPython 3.14 (``3.14t``) with an allowed-to-fail CI job that also checks importing MOABB keeps the GIL disabled, and require ``h5py>=3.16.0`` on Python 3.14+, the first h5py release with free-threaded (``cp314t``) wheels (:gh:`829` by `Bruno Aristimunha`_).
- ``nemar_subject_template`` on :class:`moabb.datasets.base.BaseDataset` now also accepts an explicit ``{moabb_subject: bids_label}`` mapping, so NEMAR deposits whose BIDS subject labels no format template can produce (``sub-zdvm``, ``sub-A01``, non-contiguous ids) are declared as data instead of by overriding ``_nemar_subject``; string templates keep working unchanged. :class:`moabb.datasets.Lioi2020_XP2` drops its ``_nemar_subject`` override for the mapping, with the same labels (:gh:`1098` by `Bruno Aristimunha`_).
- Evaluations now log datasets they drop from the paradigm's default list (``datasets=None``) at INFO instead of WARNING, so a default benchmark run no longer floods the console with expected incompatibilities; datasets passed explicitly still warn when removed (:gh:`862` by `Bruno Aristimunha`_).
- :meth:`moabb.analysis.results.Results.batch_not_yet_computed` reads just the saved subject IDs when planning which evaluations still need to run.
- Evaluations now save results as soon as they are computed instead of once per dataset: in :meth:`~moabb.evaluations.base.BaseEvaluation.process`, each ``(pipeline, subject)`` is written to the HDF5 file as soon as all of its folds have finished, so a crash later in a dataset no longer loses the subjects already evaluated. The file layout, the saved values and the ``overwrite`` / resume behaviour are unchanged: a rerun skips the saved subjects and computes only the missing ones. Writes still happen only in the main process, also with ``n_jobs > 1`` (:gh:`419` by `Bruno Aristimunha`_).
- Fetch PhysioNet ``/files/`` downloads (:class:`moabb.datasets.PhysionetMI`, :class:`~moabb.datasets.mainsah2025.Mainsah2025`) from the byte-identical AWS Open Data mirror ``physionet-open.s3.amazonaws.com`` first, falling back to ``physionet.org`` on any mirror error; ``physionet.org`` often serves ``eegmmidb`` at 10-40 kB/s and times out mid-file. Set ``MOABB_S3_MIRROR=0`` to disable (:gh:`1245` by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.Wang2026Handwriting`, a Chinese handwriting-imagery dataset from Wang et al. (2026, Scientific Data, CC-BY 4.0; figshare, BIDS): 21 healthy adults in two handwriting-imagery tasks -- CCS-HI (five Chinese character strokes) and SV-HI (six Pinyin vowels) -- each recorded in two sessions, 40 trials of 4 s per class, 32-channel 10-10 EEG at 1 kHz. The two BIDS tasks share a session and carry no run entity, so the loader keys them by task; the release's ``trial_type`` labels are normalized to the class names and the two sessions with fewer valid trials (sub-06 ses-02 SV-HI, sub-13 ses-02 CCS-HI) are kept as released (:gh:`1244` by `LiQing`_).
- Add standalone :class:`moabb.paradigms.CognitiveTask` for non-motor endogenous tasks (handwriting/stroke imagery, mental arithmetic, mental rotation, word generation, music imagery). It subclasses :class:`~moabb.paradigms.base.BaseParadigm` directly — not motor imagery — with MotorImagery-matching 8-32 Hz defaults, N-class event logic, and validity on both ``paradigm="cognitive"`` and the existing ``paradigm="imagery"`` tag (follows the Cued Cognitive Tasks branch of :gh:`1056`). :class:`moabb.datasets.Shin2017B` (mental arithmetic vs rest), :class:`moabb.datasets.BNCI2024_001` (10-letter handwritten character task) and :class:`moabb.datasets.Wang2026Handwriting` (Chinese stroke/vowel handwriting imagery) flip to ``paradigm="cognitive"`` with a new ``summary_cognitive.csv`` table, updated docstrings/METADATA, and runtime/docs/test allowlists (neural-signature handler, bubble-plot colormap, metadata catalog checks).
- :class:`moabb.datasets.Dreyer2023` (and its ``A``/``B``/``C`` subclasses) now load their EEG from NEMAR's ``nm000250`` ``sourcedata/`` store when the download provider allows it, falling back to the OSF host exactly like other NEMAR-mirrored datasets; this stops MOABB's docs/example builds from failing on OSF's ``files.de-1.osf.io`` 429 rate limiting. ``get_subject_info()`` reads the demographic ``performance.csv`` from the store once it is published there, else falls back to OSF (:gh:`1237` by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.Peters2026`, the BCI-FIT longitudinal P300 calibration dataset (Peters et al., OpenNeuro ``ds007720``, CC0; NEMAR mirror ``on007720``): five participants with ALS, 40 visits (6-10 per participant), 88 Matrix and RSVP calibration runs recorded with BciPy 2.0 and dry Wearable Sensing caps at 300 Hz, 66,150 flashes (4,109 ``Target`` / 62,041 ``NonTarget``). Sessions are visits; runs are named ``<k>matrix`` / ``<k>rsvp`` so analyses can split by layout. The closed-loop CopyPhrase runs are not loaded. Two participants switched between the DSI-Flex (7 channels) and the DSI-24 (19 channels) across visits and the caps share only Cz, P3, Pz and P4, so the default (code ``Peters2026``) returns all visits with those four channels, while ``cap="DSI-24"`` (``Peters-dsi24-2026``; 32 visits, 19 channels) and ``cap="DSI-Flex"`` (``Peters-dsiflex-2026``; 8 visits, 7 channels) return one cap's visits with its full montage. The DSI-Flex channel the README calls FCz is kept as Cz, as in the files and BciPy's device definition (FCz is that cap's ground). The RSVP P300 peaks later than the Matrix one (median 92 ms) while the flash-locked visual response does not, so it is a genuine latency difference and event times are used as released. Dataset proposed by `LiQing`_ in :gh:`1243` (:gh:`1274` by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.Yagan2023`, a P300 row-column speller dataset (Mendeley Data, CC-BY 4.0; 18 healthy subjects, 160-character copy-spelling in 10 blocks, 32-channel BrainVision EEG at 1 kHz, ~560k intensification events with an exact 2/13 target ratio per block). S14 target markers are stamped 2-3 ms after their flash in the released marker files, so each S1-S13 flash is relabelled ``Target``/``NonTarget`` by pairing it with any S14 within 10 ms (:gh:`1220` by `LiQing`_).
- Document a download-free, paradigm-only metadata preflight using the existing ``MotorImagery.is_valid`` API, including explicit ``n_classes`` semantics and unknown evaluation compatibility; add a no-I/O regression test for the recipe (by `Bruno Aristimunha`_).
- Ship MOABB's reference benchmark pipeline configs as package data and add :func:`moabb.pipelines.get_benchmark_pipelines`, so published baseline pipelines are available from normal wheel/sdist installs instead of only from a source checkout. Pipeline parsing now also accepts a single ``.py`` config and rejects valid-but-empty config directories instead of silently returning no pipelines (:gh:`1149` by `lindicaphxag-tech`_).
- Accept a metadata-aware splitter class (one that declares ``metadata_columns`` and implements ``split(self, y, metadata)``) as ``cv_class`` in :class:`~moabb.evaluations.CrossSubjectEvaluation`, :class:`~moabb.evaluations.splitters.CrossSubjectSplitter` and :class:`~moabb.evaluations.splitters.CrossSessionSplitter`. It is built with ``cv_kwargs`` and called directly instead of being wrapped as the inner groups-CV, so it can use any metadata column and leave rows out of both train and test (e.g. test one target subject on one session and drop its other sessions). Ordinary scikit-learn CVs keep the inner-CV path (:gh:`1104` by `Bruno Aristimunha`_).
- Allow :class:`~moabb.evaluations.CrossSubjectEvaluation` to accept an optional top-level ``splitter`` instance, enabling transfer-learning protocols to reuse MOABB's existing caching, parallel execution, and result handling while preserving the default protocol (:gh:`1088` by `lindicaphxag-tech`_).
- Add Leelakittisin2025 sit-stand transition imagery, PerezBlanco2026 wrist motor-execution, and Vagaja2023 VR motor-imagery datasets (:gh:`1199`) (by `Bruno Aristimunha`_).
- Add MartinezPeon2025, MILimbEEG dataset loaders with synthetic regression coverage (:gh:`1198` by `Bruno Aristimunha`_).
- Add Pan2023, Pan2025, PoloHortiguela2025 dataset loaders with synthetic regression coverage (:gh:`1197` by `Bruno Aristimunha`_).
- Add MIMED2024 and WRCC2023 MI-A/MI-B/MI-C motor-imagery datasets with isolated recording windows (:gh:`1196`, by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.MIND2026`, :class:`moabb.datasets.MOVING2024`, :class:`moabb.datasets.NeBULA2025`, and :class:`moabb.datasets.Thapa2025` large-recording motor-imagery and motor-execution datasets. Preserve the MIND acquisition-restart guard and document execution-only tasks (:gh:`1195` by `Bruno Aristimunha`_).
- Add Batista2022, Farabbi2020, Han2026, Kodera2023 and Kueper2024 dataset loaders (:gh:`1194`).
- Add Brodu2012, IMUMIA2026, Leeuwis2021, MartinezPeon2024 and PardoGarcia2026 motor-imagery dataset loaders by `Bruno Aristimunha`_ in :gh:`1193`.
- Add the continuous-recording :class:`datasets.Shin2022` and :class:`datasets.NeuroTUMBCI2025` motor-imagery datasets (:gh:`1192`, by `Bruno Aristimunha`_).
- Add the offline calibration subsets of Perdikis2018 and Alawieh2025 (:gh:`1191`) (by `Bruno Aristimunha`_).
- Add Jia2019, MIBMPI2024, Ortiz2023 and Wang2025 motor-imagery loaders (:gh:`1190` by `Bruno Aristimunha`_).
- Add three OpenNeuro motor-imagery datasets: :class:`moabb.datasets.Peterson2020`, :class:`moabb.datasets.Daly2020`, and :class:`moabb.datasets.Damm2026` (:gh:`1189`, by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.NETBCI2026` (NETBCI, Recherche Data Gouv doi:10.57745/RBJRC7): 19 subjects, 74-channel EEG, right-hand motor imagery vs rest over 4 longitudinal sessions x 6 online feedback runs; per-subject EEG is read out of the 49 GB archive by HTTP range requests (:gh:`1188` by `Bruno Aristimunha`_).
- Add four OpenNeuro motor-imagery datasets: :class:`moabb.datasets.Lee2022` (ds004022, 7 orthopedic-impairment patients, 4 upper-limb MI tasks), :class:`moabb.datasets.Lioi2020_XP1` (ds002336) and :class:`moabb.datasets.Lioi2020_XP2` (ds002338), the two EEG-fMRI right-hand MI / neurofeedback experiments of Lioi et al., and :class:`moabb.datasets.Iwama2023` (ds004444, 30 subjects, 129-channel HD-EEG, up to 16 sessions) (:gh:`1186` by `Bruno Aristimunha`_).
- Audit every dataset's ``METADATA`` and docstring against its primary paper and data-repository record: ``country`` is now an ISO 3166-1 alpha-2 code everywhere, loader declarations (``sessions_per_subject``, ``subjects``, ``runs_per_session``) and the ``summary_*.csv`` tables match what each loader actually returns, and per-dataset fields (reference/ground, hardware, filters, licence, demographics, trial counts, DOIs) are corrected with quoted evidence; ``Cattan2019_VR`` declares its two sessions, ``Nakanishi2015`` exposes subject 10, ``PhysionetMI``/``MAMEM3``/``BI2015b`` metadata now come from their own records (:gh:`1203` by `Bruno Aristimunha`_).
- Add :func:`moabb.analysis.plotting.plot_critical_difference` for comparing pipelines across complete multi-dataset benchmarks with Friedman ranks and Nemenyi critical-difference groups (:gh:`1127` by `lindicaphxag-tech`_).
- Spell MNE's renamed template montages everywhere: MNE 1.13 renamed ``standard_1005``/``standard_1020`` (and the other ``standard_*`` templates) to ``colin27_*`` (identical electrode files), warns on the old names and MNE 1.14 removes them, so every ``make_standard_montage``/``set_montage`` call in MOABB now spells ``colin27_*``. ``METADATA`` montage labels are descriptive and unchanged (:gh:`1200` by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.Ma2022`, the SHU cross-session motor-imagery dataset: 25 subjects, five sessions, 32 EEG channels at 250 Hz and 11,988 retained 4 s trials. Read the authors' EDF release and BIDS events from NEMAR ``nm000288`` (publication pending), preserving bad-channel flags. These are authors-preprocessed, concatenated imagery windows, not continuous amplifier recordings. The ``Ma-edf2022`` code prevents reuse of legacy MATLAB caches; there is no MATLAB fallback (:gh:`1178` by `LiQing`_ and `Bruno Aristimunha`_)
- Document how to add a BIDS dataset: the :class:`~moabb.datasets.base.BaseBIDSDataset` docstring now names :class:`moabb.datasets.Zhou2016` as the template subclass and lists the steps, and the dataset-submission section of the data summary links to it (:gh:`726` by `Bruno Aristimunha`_).
- Reuse the recordings discovered by :class:`~moabb.datasets.base.LocalBIDSDataset` when computing its BIDS summary (:gh:`1092` by `Bruno Aristimunha`_).
- Finish moving the BIDS conversion example to the public dataset API: it locates the original files with :meth:`~moabb.datasets.base.BaseDataset.data_path` instead of reading ``MNE_DATA`` and hard-coding the ``MNE-alexeeg-data`` folder, documents the ``format`` and ``overwrite`` options of :meth:`~moabb.datasets.base.BaseDataset.convert_to_bids`, and points to :class:`~moabb.datasets.base.LocalBIDSDataset` for loading the BIDS copy back (:gh:`1082` by `Bruno Aristimunha`_).
- Make GitHub's "Cite this repository" export the MOABB software citation as BibTeX ``@misc`` instead of ``@software``, which many bibliography styles drop together with the DOI: ``CITATION.cff`` gains a ``preferred-citation`` of type ``generic`` that reuses the same authors, title, version and DOI, matching the ``@misc`` entries already in the README and :doc:`cite`; the BibTeX block in :doc:`cite` is re-indented with spaces (:gh:`1071` by `Bruno Aristimunha`_).
- Show how to share per-trial covariances across classifiers and grid candidates in the :ref:`grid search example <sphx_glr_auto_examples_how_to_benchmark_plot_benchmark_grid_search.py>`.
- Explain the default 8-32 Hz band-pass of :class:`moabb.paradigms.MotorImagery` and :class:`moabb.paradigms.LeftRightImagery` in a Notes section: it keeps the mu and beta rhythms, limits muscle and ocular artifacts, and matches the MOABB benchmark, and the section shows how to change it (``fmin``/``fmax``), disable it (``fmin=None, fmax=None``) or use a filter bank. The defaults are unchanged (:gh:`533` by `Bruno Aristimunha`_).
- State the units returned by :meth:`moabb.paradigms.base.BaseParadigm.get_data`: the default array is in microvolts (scaled by ``dataset.unit_factor``), while ``return_epochs=True`` and ``return_raws=True`` return MNE objects in volts (:gh:`1354` by `Mark Kuang`_).
- Add :class:`moabb.datasets.Luciw2014`, the WAY-EEG-GAL grasp-and-lift dataset (Luciw et al., 2014, Scientific Data; figshare): 12 participants, 32 EEG channels at 500 Hz, nine lifting series each. Classified under the general cognitive paradigm (:class:`~moabb.paradigms.CognitiveTask`). Executed right-hand grasp (1 s from hand-movement onset) vs rest (1 s before the cue, kept only when movement-free), 6,809 trials; each trial carries the object's weight and surface as annotation extras (:gh:`942`).
- Add :class:`moabb.datasets.BNCI2015_005`, the covert shifts of attention dataset of BNCI Horizon 2020 (Treder et al., 2011, Journal of NeuroEngineering and Rehabilitation): 8 participants, 60 EEG and 2 EOG channels at 200 Hz, six runs each. Classified under the general cognitive paradigm (:class:`~moabb.paradigms.CognitiveTask`) with the six cued directions as classes. As in the paper, only the trials whose target came at least 2000 ms after the cue are used (2,490 trials), with a 0.5-2 s window after cue onset; each trial carries target latency, cue validity, hit and response latency as annotation extras (:gh:`920` by `Apoorv Saraogee`_).

API changes
~~~~~~~~~~~
- :class:`moabb.evaluations.CrossSubjectEvaluation` now rejects custom splitter outputs with more than three items instead of silently treating all middle items as calibration data; custom splitters must yield ``(train, test)`` or ``(train, cal, test)`` (:gh:`1207` by `lindicaphxag-tech`_).
- :class:`moabb.evaluations.CrossSessionEvaluation` custom cross-validation
  folds that hold out multiple sessions now emit one result row per held-out
  session instead of one aggregate row per fold. The default leave-one-session-out
  behavior is unchanged (:gh:`1210` by `lindicaphxag-tech`_).
- Saved evaluation model paths now include the paradigm and optional suffix, so
  separate benchmark runs no longer overwrite artifacts that otherwise share the
  same evaluation/dataset/subject/session/pipeline keys (:gh:`1182` by
  `lindicaphxag-tech`_). Existing legacy ``Models_*``/``GridSearch_*`` trees
  remain untouched at their historical paths and are not auto-migrated because
  those paths do not encode the missing paradigm/suffix provenance; legacy
  artifacts therefore remain manually readable in place.
- ``n_trials`` of :func:`moabb.analysis.plotting.dataset_bubble_plot` (and of the dataset dictionaries of :func:`moabb.datasets.utils.plot_datasets_grid` and :func:`moabb.datasets.utils.plot_datasets_cluster`) is now the number of trials of one subject over all its sessions, as in the summary tables; the bubble size no longer multiplies it by ``n_sessions``, which only sets the transparency (:gh:`1310` by `Bruno Aristimunha`_).

Requirements
~~~~~~~~~~~~
- Require ``mne>=1.13`` for the ``colin27_*`` montage names and :func:`mne.io.read_raw_brainvision`'s ``overrides`` (:gh:`1200` by `Bruno Aristimunha`_).
- Require ``mne-bids>=0.20`` (no change to the ``mne`` floor) (by `Bruno Aristimunha`_).

Bugs
~~~~
- Sanitize placeholder ``subject_info["birthday"]`` values (``year < 1900`` or future, such as GDF/MAT sentinel ``0001-01-01``) in :class:`~moabb.datasets.bids_interface.BIDSInterfaceRawEDF` and overwrite bogus out-of-range ``age`` entries (non-finite, ``< 0``, or ``>= 150``) in ``participants.tsv`` during ``_update_participants_tsv_locked``, preventing ``mne_bids.read_raw_bids`` from failing with ``OverflowError`` (by `Bruno Aristimunha`_).
- Fix BIDS reader ordering/run-label reconstruction and BIDS exporter round-trip fidelity in :mod:`moabb.datasets.bids_interface` and :mod:`moabb.datasets.base`: add :func:`~moabb.datasets.bids_interface.sort_bids_paths` so :class:`~moabb.datasets.base.BaseBIDSDataset`, :meth:`~moabb.datasets.base.BaseDataset._get_single_subject_data_from_nemar`, and :meth:`~moabb.datasets.bids_interface.BIDSInterfaceBase._cache_paths` sort numeric-prefixed ``session``/``run`` entities numerically instead of lexicographically; preserve ``acq-*`` suffixes via :func:`~moabb.datasets.bids_interface.run_bids_to_moabb` and exact entity matching in :meth:`~moabb.datasets.base.BaseBIDSDataset.get_additional_metadata` (avoiding ``run-1``/``run-10`` collisions); write cue-onset annotations (``interval=(0.0, tmax - tmin)``) in :meth:`~moabb.datasets.base.BaseDataset.convert_to_bids` to prevent double-shifting ``interval[0]`` on round-trip; replace trailing ``<1 s`` EDF/BDF record cropping with zero-padding in :class:`~moabb.datasets.bids_interface.BIDSInterfaceRawEDF` so final trials are never dropped; and sanitize out-of-range ``meas_date`` years (< 1950 or > current year + 1) to prevent ``OverflowError`` on BIDS read (by `Bruno Aristimunha`_).
- Fix warm local-cache checks in :class:`moabb.datasets.Forenzo2023` (recursive ``rglob("*.mat")`` avoiding redundant archive re-extraction) and :class:`moabb.datasets.CastillosCVEP100` / siblings (per-file ``osp.isfile`` check on the shared ``4Class-CVEP/`` directory) (:gh:`1441` by `Bruno Aristimunha`_).
- Fix NEMAR dataset downloads and event/unit handling across multiple loaders uncovered by the full 209-dataset validation audit: handle OpenNeuro ``DatasetDOI`` / ``Version`` compatibility checks in :func:`~moabb.datasets.download.nemar_dl` without raising ``LocalTargetError`` on subsequent calls; treat shared ``resources/`` files as dataset-wide in ``_manifest_shared_files`` (fixing :class:`moabb.datasets.Thielen2015` and :class:`moabb.datasets.Thielen2021`); align :class:`moabb.datasets.Thielen2021` ``AF3`` mapping and metadata with ``nt_cap8.loc`` (``Fpz``, with legacy ``Fz`` fallback); add :meth:`moabb.datasets.NeuroTUMBCI2025._nemar_subject_ids` and :meth:`moabb.datasets.Alawieh2025._nemar_subject_ids` for non-sequential deposit subject labels; enable ``nemar_seed_cache`` on :class:`moabb.datasets.Alawieh2025` (checking per-subject offline folders), :class:`moabb.datasets.Kueper2024`, and :class:`moabb.datasets.Lee2021Mobile`; read :class:`moabb.datasets.PhysionetMI` from NEMAR raw BIDS deposit ``on004362`` (stripping ``TASK*`` prefixes from ``T0``/``T1``/``T2`` annotations); preserve surviving row indices in all :class:`moabb.datasets.ErpCore2021` subclass ``encoding()`` methods so ``STATUS``/response drops keep sample alignment; convert unitless EDF and XDF recordings in :class:`moabb.datasets.AguileraRodriguez2025` from microvolts to Volts; and align :attr:`moabb.datasets.BNCI2015_009.METADATA` and ``summary_p300.csv`` with the distributed 250 Hz files (by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Liu2024` shifting trial labels on subjects 20 and 43: ``create_event_array()`` paired the labels with the first ``len(event_category)`` requested triggers, so stray value-2 triggers were taken as motor-imagery onsets. A motor-imagery onset is now a value-2 trigger immediately followed by the value-3 break trigger 4 s later; stray, trailing and interrupted triggers are ignored, and the optional instruction/break events are paired with the completed trials (:gh:`1424` by `lindicaphxag-tech`_).
- Fix the default epoch window of :class:`moabb.datasets.GuttmannFlury2025_MI` and :class:`moabb.datasets.GuttmannFlury2025_ME`: the ``Trig`` marker fires at fixation onset, about 2.18 s before the left/right cue, so ``interval`` is now ``[2.18, 6.18]`` and epochs cover the 4 s task period instead of the fixation cross (:gh:`1416` by `lindicaphxag-tech`_).
- Fix :class:`moabb.datasets.Yang2025` scaling unrecognized BDF microvolt channels (``?V`` / ``n/a``) by ``1e-9`` instead of ``1e-6``, while leaving recognized-unit and stimulus channels untouched (:gh:`1422` by `lindicaphxag-tech`_).
- Fix compatibility with scikit-learn 1.10, where :class:`sklearn.pipeline.Pipeline` defaults ``transform_input`` to ``("X_val",)``: the shared OAS covariance step of grid searches and the single-render pipeline digest were silently skipped (by `ptlnextdoor`_).
- :class:`moabb.datasets.Dreyer2023` and :class:`moabb.datasets.Dreyer2023A` no longer return subject 13's sixth run (``R6online``), from either the NEMAR store or OSF: in the authors' archive (Zenodo 10.5281/zenodo.8089820 and its two earlier versions) its file, ``A13_R6_onlineT.gdf``, contains the EEG of subject 14's third run under a different label sequence, so subject 13 now has 5 runs and 200 trials instead of 6 and 240, and ``Total_trials`` in the imagery summary table is 14280 for :class:`moabb.datasets.Dreyer2023A` and 20760 for :class:`moabb.datasets.Dreyer2023` (:gh:`1414` by `Bruno Aristimunha`_).
- Fix three docstrings that name a parameter the callable does not take, so the name a reader copies out of the rendered documentation can now be passed: :func:`moabb.analysis.analyze` documented a stale ``path`` and not its ``name``, ``moabb.benchmark._inc_exc_datasets`` documented ``datasets`` for ``paradigm_datasets``, and :class:`moabb.datasets.compound_dataset.CompoundDataset` documented ``sessions_per_subject``, which it derives from ``subjects_list`` (:gh:`1405`).
- Fix the licence recorded for :class:`moabb.datasets.Zhou2016` (``CC0-1.0``, as registered for the authors' figshare deposit, instead of ``CC-BY-4.0``) and the DOI in the module docstring, which pointed to another article (:gh:`1418` by `Bruno Aristimunha`_).
- Fix the neural signature of SSVEP datasets, which read the SNR and drew the marker lines at the integer event codes instead of the stimulus frequencies.
- Fix :class:`~moabb.evaluations.splitters.WithinSessionSplitter` and :class:`~moabb.evaluations.splitters.WithinSubjectSplitter` ``get_n_splits`` disagreeing with ``split`` for inner CVs whose fold count depends on the data (e.g. ``LeaveOneGroupOut``, ``LeaveOneOut``) and raising ``TypeError`` for callable ``cv_kwargs``.
- Fix ``ValueError: could not broadcast input array`` when a filter-bank paradigm such as :class:`~moabb.paradigms.FilterBankLeftRightImagery` uses ``match_all`` with ``channel_merge_strategy="union"`` (by `ptlnextdoor`_).
- Fix :class:`moabb.datasets.preprocessing.RawToEpochs` with ``interpolate_missing_channels=True`` raising ``RuntimeError`` on a recording that is not preloaded (by `ptlnextdoor`_).
- Skip runs without trial annotations in :class:`~moabb.datasets.preprocessing.SetRawAnnotations` when the recording has no stim channel, instead of raising ``ValueError: Could not find any of the events you specified.`` (by `ptlnextdoor`_).
- Fix a tuple or set of metrics passed as ``scorer`` to a paradigm giving ``NaN`` scores in :class:`~moabb.evaluations.WithinSessionEvaluation` and a ``TypeError`` in :class:`~moabb.evaluations.CrossSubjectEvaluation`; it now behaves like a list (:gh:`1438` by `ptlnextdoor`_).
- Fix :class:`~moabb.paradigms.FixedIntervalWindowsProcessing` and its filter bank variant shifting every window by the dataset's ``interval[0]`` and dropping the last window, e.g. on :class:`~moabb.datasets.BNCI2014_001` (:gh:`1440` by `ptlnextdoor`_).
- Skip recordings shorter than one window in :class:`~moabb.paradigms.FixedIntervalWindowsProcessing` instead of raising ``TypeError: object of type 'NoneType' has no len()``.
- Fix :class:`moabb.paradigms.MotorImagery` raising ``TypeError`` when ``events`` is given without ``n_classes``, and keeping the class count of the first dataset when later datasets have a different number of classes.
- :meth:`moabb.paradigms.base.BaseParadigm.get_data` now raises a ``ValueError`` for ``return_epochs=True`` with several filters. It used to return the epochs of all bands stacked against the labels of one band, so labels no longer matched epochs after the first run.
- Fix :func:`moabb.datasets.utils.find_intersecting_channels` returning upper-cased names such as ``FP1`` and ``FPz`` instead of the dataset's ``Fp1`` and ``Fpz``, which made ``channels=`` fail with ``Missing channels`` (by `ptlnextdoor`_).
- Fix :class:`moabb.datasets.preprocessing.SetRawAnnotations` shifting trials earlier by ``first_samp`` and dropping annotation extras on recordings with a measurement date, a non-zero ``first_samp`` and existing annotations (by `ptlnextdoor`_).
- Fix :class:`moabb.datasets.compound_dataset.CompoundDataset` ignoring the ``runs`` of a subject entry when ``sessions`` is ``None``: every run of every session was returned instead of the selected ones (by `ptlnextdoor`_).
- Fix :meth:`moabb.paradigms.base.BaseParadigm.get_data` with ``additional_metadata`` returning rows for every event of the dataset instead of the paradigm's events, which misaligned the metadata with the trials and made ``return_epochs=True`` raise ``ValueError``. Datasets without an ``events.tsv`` now keep the default metadata columns instead of an empty DataFrame (:gh:`1435` by `ptlnextdoor`_).
- Fix :class:`moabb.datasets.compound_dataset.CompoundDataset` labelling trials with the first dataset's event names, which silently swapped labels or raised ``KeyError`` when datasets use different trigger codes (by `ptlnextdoor`_).
- Remove deprecation and future warnings across tests, documentation and examples: import OptunaSearchCV from ``optuna-integration``, migrate CodeCarbon configs to ``output_methods``, use current matplotlib/seaborn/pandas APIs in plotting, pass ``on_bad_position`` when interpolating synthetic channels, normalize the deprecated ``standard_1005`` montage name, extract TAR archives with ``filter='data'``, and drop ``inplace=True`` DataFrame drops. Raise dependency floors (``pandas>=2.2``, ``scipy>=1.13``, ``matplotlib>=3.8``, ``seaborn>=0.13``, ``pooch>=1.8``) and add ``hedtools`` to the tests extra (by `Bruno Aristimunha`_).
- Fix :meth:`~moabb.pipelines.classification.SSVEP_TRCA.predict_proba` of :class:`~moabb.pipelines.classification.SSVEP_TRCA`, :class:`~moabb.pipelines.classification.SSVEP_TRCA_R`, :class:`~moabb.pipelines.classification.SSVEP_SSCOR` and :class:`~moabb.pipelines.classification.SSVEP_TDCA` returning negative values, and make ``classes_`` hold the predicted labels so the classifiers can be refit on another label set (by `ptlnextdoor`_).
- Fix :func:`moabb.analysis.meta_analysis.find_significant_differences` misaligning dataset ``nsub`` weights and failing on partial pipeline coverage when the fallback path is used.
- Fix :class:`moabb.pipelines.classification.SSVEP_CCA` and the other SSVEP classifiers, :class:`~moabb.pipelines.utils.FilterBank` and the feature transformers not being recognised as classifiers or transformers by scikit-learn 1.6+, which made two-class SSVEP evaluations with the default ``roc_auc`` scorer fail (by `ptlnextdoor`_).
- Return only the requested subjects from :meth:`~moabb.evaluations.base.BaseEvaluation.process` when a score cache also contains other participants. Benchmark reports now use the selected cohort size.
- Link dataset pages to the MOABB catalogue with ``includedInDataCatalog``, the field Google Dataset Search uses for catalogue membership. Dataset pages now publish the data licence when a licence URL is known. The old Lenaig2026 URL redirects to Gueho2026, and the citation and benchmark links work from nested pages (:gh:`1377` by `Morgan Hough`_).
- :class:`moabb.datasets.AlexMI` and :class:`moabb.datasets.PhysionetMI` verify downloads against published SHA-256 checksums and read each cached recording once to verify it. A failed forced refresh through :func:`moabb.datasets.download.data_dl` preserves the previous file.
- Use matching BIDS sidecars when counting EEG channels, and distinguish manufacturer-only and mixed amplifier descriptions in dataset summaries.
- Preserve complete Schrag2026 subject recordings across simultaneous downloads and failed refreshes. The local NEMAR store now resolves nested recordings at any depth, and assembling variable-shaped trials uses NumPy's object iterator.

- Preserve scores and reports for both array and MNE epochs pipelines in :func:`moabb.benchmark`. Runs with multiple evaluations write reports in separate evaluation directories.
- Report per-subject trial counts in dataset metadata, document variation across subjects and cohorts, and distinguish protocol counts from released events (:gh:`1202`, :gh:`1363` by `Afnan Mojumder`_).
- Apply the requested L1/L2 mixing ratio in the Elastic Net reference pipeline and examples on scikit-learn 1.6 and 1.7. The corrected estimators have distinct saved-score keys on those versions.
- Fix :class:`moabb.paradigms.FilterBankSSVEP` filtering every dataset with the bands of the first one it processed. With ``filters=None`` the bands are set around the event frequencies of the dataset, but ``prepare_process`` stored them in ``filters``, so the next dataset passed through the same paradigm instance (an evaluation or :func:`moabb.benchmark` over several datasets) kept the first dataset's bands and their number: after :class:`moabb.datasets.Kalunga2016` (13, 17 and 21 Hz), the 12 frequencies of :class:`moabb.datasets.Nakanishi2015` (9.25 to 14.75 Hz) were filtered at 13, 17 and 21 Hz only. The bands are now derived from the events of each dataset (:gh:`1368` by `Sriz Debnath`_).
- Fix :class:`moabb.paradigms.SSVEP`, :class:`moabb.paradigms.FilterBankSSVEP`, :class:`moabb.paradigms.CVEP` and :class:`moabb.paradigms.FilterBankCVEP` raising ``TypeError`` when created with ``events`` and without ``n_classes`` (e.g. ``SSVEP(events=["13", "17"])``): the check of ``n_classes`` against the number of events compared ``None`` with an integer. ``n_classes=None`` now keeps every requested event, as it does for :class:`moabb.paradigms.MotorImagery` (:gh:`1369` by `Sriz Debnath`_).
- Fix :func:`moabb.analysis.meta_analysis.compute_pvals_perm` p-values that were too small when permuted sums tie with the observed sum, which is common for accuracy-type scores: floating-point rounding dropped the ties from the count. The comparison now uses a tolerance relative to the summed absolute differences, so exact and randomized p-values correctly include tied permutations.
- Fix :class:`moabb.evaluations.CrossSubjectEvaluation` raising ``ValueError`` when both ``n_splits`` and ``random_state`` are set. scikit-learn's ``GroupKFold`` refuses a seed while ``shuffle`` is False, so the seed is no longer passed in that case and the folds stay the same (by `ptlnextdoor`_).
- Fix :class:`moabb.datasets.RomaniBF2025ERP` unpacking ``BIDS.zip`` outside its own cache folder, which left the loader unable to find subjects (:gh:`1372` by `Don Yin`_).
- Importing :mod:`moabb.analysis.plotting` no longer changes the global matplotlib style of the whole process. It used to call ``seaborn.set_theme`` at import time, so every figure of a program that imported it got a serif font, grid lines and zero-length ticks (39 ``rcParams`` changed), which forced downstream tutorials, e.g. braindecode's, to call ``plt.rcdefaults()``. MOABB's plotting functions now apply the MOABB style only while they draw, through ``plt.rc_context``, and their figures are pixel-identical to before; ``moabb.analysis.style.set_moabb_defaults()`` still applies the style globally for anyone who wants it (:gh:`1370` by `Bruno Aristimunha`_).
- Fix :class:`moabb.paradigms.MotorImagery` ignoring ``n_classes`` when ``events=None``: it returned every event of the dataset, so ``MotorImagery(n_classes=2)`` on a 4-class dataset gave 4 classes. It now keeps the first ``n_classes`` events, as :class:`moabb.paradigms.FilterBankMotorImagery` does. A paradigm created without ``n_classes`` still takes every event of each dataset; the neural-signature figures keep plotting every class (:gh:`1361` by `SID-6921`_).
- Fix :class:`moabb.datasets.preprocessing.RawToEvents` failing with ``ValueError`` when an ``event_id`` value is a list of codes, e.g. ``{"left": [1, 3]}``. A stimulus channel preserves the original codes, class-name annotations use the first configured code for each class, and P300 epoching and labels follow the relabelled codes (:gh:`1367` by `Kalle Mäkelä`_).
- Place the 16 :class:`moabb.datasets.Brandl2020` channels that carry the Berlin lab's labels for intermediate sites at the 10-5 electrodes where the release's ``mnt.mat`` puts them, keeping their labels: ``CFC1``-``CFC8``, ``CCP7`` and ``CCP8``, which MNE's montages lack, had NaN positions, and ``CCP1``-``CCP6`` were placed at the same-named 10-5 sites about 2 cm from their own (``CCP1h``-``CCP6h``). ``METADATA.acquisition.sensors`` now lists the 63 recorded labels: it listed 18 sites the cap does not have (e.g. ``AF7``, ``TP9``, ``Oz``) and missed ``F9``, ``F10`` and the 16 Berlin labels (:gh:`1364` by `Bhargav Kowshik`_).
- Fill and correct the EEG ``reference`` and ``ground`` acquisition metadata from each dataset's sources. Set the values a paper, data record or released file states for :class:`moabb.datasets.Han2026`, :class:`moabb.datasets.Beetl2021_B`, :class:`moabb.datasets.Mainsah2025_F`, :class:`moabb.datasets.Mainsah2025_I`, :class:`moabb.datasets.Mainsah2025_J`, :class:`moabb.datasets.PoloHortiguela2025`, :class:`moabb.datasets.Yang2025`, :class:`moabb.datasets.Stieger2021` and :class:`moabb.datasets.Liu2025` (ground only), and the values fixed by the hardware for :class:`moabb.datasets.MAMEM1`, :class:`moabb.datasets.MAMEM3` and :class:`moabb.datasets.Gueho2026`. Correct :class:`moabb.datasets.BNCI2015_004` (left mastoid reference, right mastoid ground, no ``re_reference``), :class:`moabb.datasets.MIBMPI2024` (the channel-mean subtraction stays in ``re_reference`` only), :class:`moabb.datasets.Weibo2014` (no ``re_reference``) and :class:`moabb.datasets.Shin2022` (``None`` instead of ``"unknown"``), and record that the released :class:`moabb.datasets.Jia2019` data are average-referenced. For :class:`moabb.datasets.PhysionetMI` and 16 other datasets whose sources do not state the reference, the field stays ``None`` and the docstring says what was checked (:gh:`540` by `Bhargav Kowshik`_).
- Fix :class:`~moabb.datasets.compound_dataset.CompoundDataset` bypassing the inner dataset's NEMAR ``sourcedata/`` store when loading subjects: :meth:`~moabb.datasets.compound_dataset.CompoundDataset._prefetch_nemar_sourcedata`, :meth:`~moabb.datasets.compound_dataset.CompoundDataset._get_single_subject_data`, and :meth:`~moabb.datasets.compound_dataset.CompoundDataset.data_path` now prefetch, seed, and activate the inner dataset's NEMAR ``sourcedata/`` store so compound datasets wrapping NEMAR-mirrored datasets (such as :class:`moabb.datasets.Cattan2019_VR` and :class:`moabb.datasets.BI2014a` in Tutorial 5) serve from NEMAR instead of hitting upstream Zenodo (:gh:`1358`, :gh:`1359` by `Bruno Aristimunha`_).
- Second-pass paper-by-paper audit across all 206 dataset classes against their primary publications and repository records: fix channel-type mappings in :class:`moabb.datasets.BNCI2003_004` (``AA``..``AG`` set as ``eeg``, ``AH`` as ``eog``), :class:`moabb.datasets.Cattan2019_VR` (``Fp1`` kept as ``eeg``), :class:`moabb.datasets.Liu2024` (``ECG`` channel type ``ecg`` instead of ``misc``), and :class:`moabb.datasets.Huebner2017` / :class:`moabb.datasets.Huebner2018` (EOG channels ``EOGvu``/``EOGh``/``VEOG``/``HEOG`` counted in ``METADATA.acquisition.channel_types`` and ``AuxiliaryChannelsMetadata``), and enrich missing ``METADATA`` fields (demographics, hardware, references, filters, trial counts, DOIs, funding, ethics, and data URLs) across 137 dataset modules (:gh:`1350`, :gh:`1353` by `Bruno Aristimunha`_).
- Render motor-execution datasets (:class:`moabb.datasets.Thapa2025`, :class:`moabb.datasets.Kueper2024`, :class:`moabb.datasets.NeBULA2025`, :class:`moabb.datasets.PerezBlanco2026`, :class:`moabb.datasets.Schirrmeister2017`, :class:`moabb.datasets.GuttmannFlury2025_ME`, and :class:`moabb.datasets.Wu2020`) as **Motor Execution** instead of **Motor Imagery** in the automated Stimulus Protocol timeline diagram, dataset webpage header, and metadata catalog (reported by Bhoj Raj Thapa, fixed by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Kueper2024` keeping error trials (rest shorter than 5 s, marker ``S3``) and additional trials (``S27``) as movement events: only onsets followed by the end-of-correct-trial marker ``S128`` are kept, 40 per recording set. Also download the subjects a partial cache lacks instead of returning no runs: ``data_path`` checked only that the dataset folder existed, so a cache from version 1 or from the NEMAR deposit (subjects 1-8) would have loaded subjects 9-14 empty (:gh:`1333` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Cho2017` giving the pre-cue segment a class-dependent offset. The GigaDB files store each class as a stream of tiled 7-s trial blocks (2 s fixation, then the cue), and the loader removed the mean of each class stream as a whole; since some participants make a sustained eye movement toward the imagined hand after the cue, that mean differs by class, so without a high-pass filter (``fmin=None``) the pre-cue segment of every trial carried an offset of about half the post-cue step, with the opposite sign. The loader now removes from each block the mean of its own fixation period (subject 5, F8-F7 in the second before the cue, right minus left: -4313 before, +7 after, in file units). The default 8-32 Hz band and the default 0-3 s interval give identical data. A high-pass of 0.1-1 Hz removes the mean of the tiled block pattern itself and puts the offset back whatever the loader does; the docstring now documents the data layout and recommends the default ``fmin`` or a pre-cue ``baseline`` in that case. Adds an offline regression test on a synthetic tiled file (:gh:`1340` by `Yiheng Li`_).
- Fix :func:`moabb.analysis.plotting.summary_plot` raising ``ValueError: The truth value of a Series is ambiguous`` when two pipeline names shorten to the same first word, such as ``Tangent Space LR`` and ``Tangent Space SVM Grid`` from ``pipelines/``. It now keeps the full names and logs a warning, the same as ``analyze`` already does (by `Iain`_).
- Fix :class:`moabb.datasets.Gao2026` returning EEG amplitudes 256 times too small. The loader divided every EEG channel by 256, assuming the BDF header's 16-bit digital range (-32768..32767) was wrong for 24-bit data. It is not: each released file stores values within that range and sets its physical range to its own largest sample (10 mV to 375 mV across the 125 recordings), so MNE's header calibration already gives the correct amplitudes (median channel SD about 9 µV at 1-40 Hz, Fp1/Fp2 blinks about 250 µV, occipital visual evoked responses about 10 µV; 0.03 µV, 1 µV and 0.04 µV after the division). Adds a regression test on a synthetic BDF stored the same way (:gh:`1330` by `Adam Rolander`_).
- Fix the evaluations returning each result several times when datasets share a processing pipeline (e.g. :class:`~moabb.datasets.fake.FakeDataset` instances that differ only in their channels): ``process`` collected the whole results group of the pipeline for every dataset, instead of the rows of that dataset (:gh:`1305` by `Quentin Barthelemy`_).
- Fix :class:`moabb.datasets.HefmiIch2025` returning subjects made of other people's sessions. The figshare file names carry no subject (``1_epo.mat``, ``2_epo.mat``, ``3_epo.mat``), and the loader grouped the EEG epoch files by figshare upload order, starting a new subject at every ``1_epo.mat``: 23 of its 37 subjects mixed sessions of two to four people, 31 of the 37 people were split over two or three subjects, and subjects had up to 6 sessions. Subjects and sessions now follow the depositor's folders, which the ``folder_structure`` of the figshare record (article 28955456, version 4) gives for every file and which the article's ZIP uses: subjects 1-17 are ``epo_data/Normals/EEG/subject1`` to ``subject17`` (healthy controls), subjects 18-37 are ``epo_data/Patients/EEG/subject1`` to ``subject20`` (ICH patients), and session ``str(k - 1)`` is the file ``<k>_epo.mat``: 98 sessions (1-3 per subject, consecutive runs of one visit) and 2,940 trials instead of the 3,330 the metadata declared. The creation times in the files' MAT headers agree with these folders. The loader ships the mapping with the size and MD5 of every file, checks each file against them, and stores the files under the depositor's paths; the NEMAR deposit ``nm000347`` (v1.0.5) has been re-filed under the same depositor folders (``sub-01``..``sub-37``) and serves them. **Delete cached HefmiIch2025 epochs and saved results computed before this fix and recompute them:** MOABB has no per-dataset cache version, so a cache built with the former grouping is otherwise reused as is. The previously downloaded ``subNN_k_epo.mat`` files and ``manifest.json`` in ``MNE-hefmiich2025-data`` are no longer read and can be deleted (:gh:`1326` by `Bruno Aristimunha`_).
- Fix the evaluations training and scoring filter-bank pipelines on the first band only: since 1.4.0 (:gh:`774`), :class:`moabb.evaluations.base.BaseEvaluation` passed ``get_data`` the processing pipeline of the first filter alone, so with :class:`moabb.paradigms.FilterBankLeftRightImagery`, :class:`moabb.paradigms.FilterBankMotorImagery` or :class:`moabb.paradigms.FilterBankSSVEP` the data reaching an array pipeline had one band instead of one per filter (shape ``(n_trials, n_channels, n_times, 1)``). FBCSP and the SSVEP MDM, TS + LR and TS + SVM pipelines scored well below their published values (Nakanishi2015 SSVEP TS + LR 0.26 instead of 0.87; with every band, 0.89). Epoch-based pipelines (TRCA, TDCA, CCA, deep learning) were not affected. Results of filter-bank pipelines computed with MOABB 1.4.0 to 1.7.2 must be recomputed (:gh:`1291` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.BNCI2015_004` names its five mental tasks again (word association, mental subtraction, spatial navigation, right hand and feet imagery, coded 1-5 as in the .mat files) and epochs the imagery period [3, 10] s; since v1.5 the events were those of another dataset, the window covered the fixation cross, and :class:`moabb.paradigms.MotorImagery` rejected the dataset (:gh:`1323` by `Bruno Aristimunha`_)
- :class:`moabb.datasets.Wang2016` lists all 35 subjects (S35.mat was never loaded) (:gh:`1322` by `Rızgar Ozan`_, merged in :gh:`1323`)
- :class:`moabb.datasets.BNCI2014_002` cites Steyrl et al. 2016 (DOI 10.1515/bmt-2014-0117) again, not a 2012 review (:gh:`1323` by `Bruno Aristimunha`_)
- ``METADATA.experiment.events`` of :class:`moabb.datasets.BNCI2014_002`, :class:`moabb.datasets.BNCI2014_004`, :class:`moabb.datasets.BNCI2014_008`, :class:`moabb.datasets.BNCI2014_009` and :class:`moabb.datasets.BI2015b` equal the datasets' ``event_id`` (:gh:`1323` by `Bruno Aristimunha`_)
- Fix the trial and session counts of the dataset summary tables and of :func:`moabb.analysis.plotting.dataset_bubble_plot`. ``#Trials / class`` counts every session and run of one subject, but the bubble size multiplied it again by ``#Sessions`` (BNCI2014_004 was drawn with 3,600 trials per subject instead of 720, EPFLP300 with 13,216 instead of 3,304), and ``scripts/generating_metainfo.py`` computed ``Total_trials`` as ``#Sessions`` x ``#Runs`` x the first subject's trials of all sessions x ``#Subj`` (62,208 instead of 5,184 for BNCI2014_001). The rows of BNCI2014_001, BNCI2014_002, BNCI2014_004, BNCI2015_001, Cho2017, Lee2019_MI, PhysionetMI, Schirrmeister2017, Shin2017A, Weibo2014, Zhou2016, MAMEM1, MAMEM2, MAMEM3, BI2013a, BI2014a, BI2015a, Cattan2019_VR, Huebner2017, Huebner2018 and Sosulski2019 now give the counts the loaders return, checked on every subject (Huebner2017 and Huebner2018 gave the trials of one run, 364 NT / 112 T, instead of 9,826 NT / 3,024 T and 10,920 NT / 3,360 T over three sessions). The rows of BCIComp2020UpperLimb, Brandl2020, Dreyer2023 (and A, B, C), Gao2026, GuttmannFlury2025_MI, GuttmannFlury2025_ME, GuttmannFlury2025_SSVEP, HefmiIch2025, Jeong2020, Ofner2017, Tavakolan2017, Wang2026Handwriting, Yang2025, Zhou2020 and Zuo2025 (a per-session or per-run ``#Trials / class``; Yang2025 and Wang2026Handwriting also list the 2 and 11 classes their loaders return by default) and of BNCI2015_004, Kaneshiro2015, Liu2025 and Shin2017B (a ``Total_trials`` multiplied by the sessions or runs, or missing the subjects) now follow the counts their documentation states. When subjects have different numbers of sessions, ``#Sessions`` now starts with that of a typical subject, the number the plots read: BI2013a ``1 (8 for subjects 1-7)`` instead of ``8 for subjects 1-7 else 1``, Sosulski2019 60 instead of 80, and BNCI2015_001, Gao2026, GuttmannFlury2025_*, Kaya2018, Liu2025, Ortiz2023, Peters2026, RomaniBF2025ERP and Thapa2025. The column definitions of :doc:`dataset_summary` state these conventions (:gh:`1310` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Lee2021Mobile_ERP` and :class:`~moabb.datasets.Lee2021Mobile_SSVEP` now always download the original recordings from OSF: the project (``r7s9b``) stores every BrainVision file twice under the same file name, as the BIDS copy ``/sub-XX/ses-YY/eeg/`` (73 channels at 100 Hz, EEG merged with the IMU channels) and as ``/sourcedata/sub-XX/ses-YY/eeg/`` (50 channels at 500 Hz). The listing kept only file names and the loader took whichever copy OSF listed first, so which recording a subject got depended on OSF's listing order, and the ``.vhdr``, ``.eeg`` and ``.vmrk`` of one recording could come from different copies. :func:`moabb.datasets.download.create_metainfo_osf` now returns each file's OSF ``path``, the loader takes the BrainVision files from ``/sourcedata/`` only and raises ``FileNotFoundError`` when one of them is not listed there, and ``force_update=True`` now replaces files already in the cache. Cached files keep their location and names. ``METADATA`` now says 500 Hz and 48 EEG + 2 EOG channels, which is what the loader returns, instead of the 100 Hz / 73 channels of the BIDS copy (:gh:`1297` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Kodera2023` returning two sampling rates: the 14 subjects of the 2020-2021 recordings are at 500 Hz and the 15 of the 2021-2023 recordings at 1000 Hz (checked on every header of the archive), while ``METADATA`` said 500 Hz. Without a paradigm ``resample``, a call mixing both setups built epochs of 2001 and 4001 samples and stopped in ``np.concatenate``. By default all 29 subjects now return the nine shared channels at 500 Hz (the 1000 Hz recordings are resampled when loaded). The new ``cohort`` option returns one setup with its full montage: ``cohort="16ch"`` (code ``Kodera-16ch2023``) the 14 2020-2021 subjects with all 16 scalp channels at 500 Hz, ``cohort="9ch"`` (code ``Kodera-9ch2023``) the 15 2021-2023 subjects at the native 1000 Hz; a subject of the other setup raises a ``ValueError`` and downloads are shared. Cached ``Kodera2023`` epochs and results of subjects 3-10, 16, 17, 22, 23 and 27-29 computed at 1000 Hz must be deleted and recomputed (:gh:`1276` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.PerezBlanco2026` returning one run at another sampling rate: ``sub-09`` ``run-01`` is stored at about 1200 Hz (EDF header 1199.4 Hz) while the other 447 runs of the 45 subjects are at 512 Hz, so any paradigm call including subject 9 stopped in ``np.concatenate`` ("the array at index 0 has size 1281 and the array at index 2 has size 3000"). The loader now resamples any run that is not at 512 Hz to 512 Hz after locating its events. Cached ``PerezBlanco2026`` epochs and results of subject 9 must be deleted and recomputed (:gh:`1277` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Zhang2017` no longer guesses channel names for files it was not checked against. Every released file has 17 channels and an empty BCI2000 ``ChannelNames`` parameter (all 180 ``.dat`` files of the 12 subjects, checked) and keeps the EGI sensor order ``E1``-``E16``, ``E28``. Before, a file with another channel count got ``EEG001``.. names and a file with header names got those labels, which would have given its subject a channel set of its own; such files now raise a ``ValueError``. The returned data are unchanged (:gh:`1278` by `Bruno Aristimunha`_).
- The Castillos2023 c-VEP datasets (:class:`moabb.datasets.CastillosBurstVEP100`, :class:`~moabb.datasets.CastillosBurstVEP40`, :class:`~moabb.datasets.CastillosCVEP100`, :class:`~moabb.datasets.CastillosCVEP40`) now return the same 28 EEG channels, in one order, for every subject. The released files use two 32-channel layouts: subjects 1, 5, 6, 7, 11 and 12 carry the LiveAmp-32 labels (F9, P9, P10, F10) and subjects 2, 3, 4, 8, 9 and 10 the actiCAP-32 labels (FT9, TP9, TP10, FT10), in a different channel order, so arrays mixing the two groups stacked different electrodes at the same index (e.g. index 9 was CP5 for subject 1 and TP9 for subject 2) and ``return_epochs=True`` failed with "epochs[1].info['ch_names'] must match". The four layout-specific electrodes are dropped; ``METADATA`` and the summary table list 28 channels. Cached Castillos2023 epochs and saved results must be deleted and recomputed (:gh:`1282` by `Bruno Aristimunha`_).
- Fix the Castillos2023 c-VEP loaders (:class:`moabb.datasets.CastillosBurstVEP100`, :class:`~moabb.datasets.CastillosBurstVEP40`, :class:`~moabb.datasets.CastillosCVEP100`, :class:`~moabb.datasets.CastillosCVEP40`) failing for every subject with ``ValueError: The event_id dictionary has values that do not match any event codes ... Missing event codes: [0]``: the trial labels were a view of ``epochs.events``, so making them 0-based also rewrote the epochs' event codes, which MNE now checks when the epochs are read. The labels are now a copy, and all 12 subjects of the four datasets load again (:gh:`1279` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.PhysionetMI` failing in every paradigm call that mixes subjects 88, 92 or 100 with other subjects: these three subjects were recorded at 128 Hz (every imagery and execution run) and the other 106 at 160 Hz, so ``LeftRightImagery().get_data(PhysionetMI(), subjects=[1, 88])`` stopped in ``np.concatenate`` ("the array at index 0 has size 481 and the array at index 6 has size 385") and ``return_epochs=True`` in ``concatenate_epochs`` ("epochs[6].info['sfreq'] must match"); the docstring only mentioned subject 88. The loader now resamples any run that is not at 160 Hz to 160 Hz, so all 109 subjects load together. Cached epochs and saved results that include subjects 88, 92 or 100 must be deleted and recomputed (:gh:`1280` by `Bruno Aristimunha`_).
- Fix the BigP3BCI loaders (:class:`moabb.datasets.Mainsah2025_A` to :class:`moabb.datasets.Mainsah2025_S2`) returning slightly different sampling rates from run to run (e.g. 256.0, 256.00008 and 256.00009 Hz within one subject): every EDF stores the run as one data record whose 8-character duration field is truncated, so the rate MNE derives from the header is off by less than 1 ppm and differs per file. Arrays were unaffected, but ``return_epochs=True`` (and anything concatenating epochs, e.g. deep-learning pipelines) stopped with "epochs[3].info['sfreq'] must match" even for a single subject. Runs whose header rate is explained by this truncation are now relabelled at exactly 256 Hz (no resampling; the samples are unchanged), and any other rate raises. Cached ``Mainsah2025-*`` epochs computed before this fix carry the per-file rates and should be deleted and recomputed (:gh:`1281` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Ofner2017` returns the same channel names in the same order for every run, which ``return_all_modalities`` needs: subject 1's execution runs store the EOG channels as eog-r, eog-m, eog-l (all other runs: eog-l, eog-m, eog-r), so arrays with EOG swapped eog-l and eog-r, and its imagination runs hold 13 placeholder channels ``armeodummy-0``..``armeodummy-12`` (random values) instead of the Armeo arm-kinematics channels; ``MotorImagery().get_data(Ofner2017(return_all_modalities=True), subjects=[1], return_epochs=True)`` failed with "epochs[10].info['ch_names'] must match". The EOG channels are now reordered by name and the placeholders renamed to the Armeo names and set to 0, the value returned for runs without Armeo recording (NaN in 270 of the 300 released runs); ``METADATA`` lists the Armeo names. The default EEG-only output is unchanged. Cached Ofner2017 epochs and results computed with ``return_all_modalities`` must be deleted and recomputed (:gh:`1283` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Chang2025` silently skipping subjects 10, 15, 19, 20, 24 and 25 on a fresh download ("Subject directory for S211 not found ... Skipping"): the figshare ZIPs are split by original subject ID (S201-S230, without S207 and S218), but the loader chose the ZIP by MOABB subject number, so these six subjects fetched the neighbouring ZIP and returned no data unless the next subject had been loaded first. The ZIP is now chosen by original ID. Results computed with these subjects missing should be recomputed (:gh:`1284` by `Bruno Aristimunha`_).
- The NEMAR sourcedata prefetch of :meth:`~moabb.datasets.base.BaseDataset.get_data` now also fetches the files a deposit's provenance attributes to no subject (montages, band and interval definitions, shared tables), which every subject's load reads: before, a per-subject prefetch skipped them and the loader fetched them from the upstream host, e.g. :class:`~moabb.datasets.Brandl2020`'s ``mnt.mat`` from DepositOnce with the default ``"auto"`` provider, or failed under ``"nemar"``. A store that lacks them is no longer reported as complete (by `Bruno Aristimunha`_).
- :func:`moabb.datasets.download.download_if_missing` now takes a missing file from the active NEMAR store, as :func:`~moabb.datasets.download.data_dl` already did, so a file a deposit keeps in its ``sourcedata/`` under the URL's trailing path segments no longer comes from the upstream host. This serves :class:`~moabb.datasets.mainsah2025.Mainsah2025`'s PhysioNet index ``SHA256SUMS.txt`` from ``sourcedata/SHA256SUMS.txt`` of each study's deposit once that file is added there, the last request those loaders still sent to PhysioNet with the default provider (:gh:`1294` by `Bruno Aristimunha`_).
- Archive-based loaders no longer download the archive when NEMAR already served its contents: NEMAR deposits mirror the extracted members, not the ``.zip``, so the URL lookup in :func:`moabb.datasets.download.data_dl` could not match and :class:`~moabb.datasets.BI2012`, :class:`~moabb.datasets.BI2014a`, :class:`~moabb.datasets.BI2014b`, :class:`~moabb.datasets.BI2015a`, :class:`~moabb.datasets.BI2015b`, :class:`~moabb.datasets.BNCI2019_001`, :class:`~moabb.datasets.BNCI2025_001` and :class:`~moabb.datasets.Hinss2021` fetched the whole archive from the upstream host even with the default ``"auto"`` provider. They now ask the new :func:`moabb.datasets.download.fill_from_store` for the members they read (located with the new :func:`~moabb.datasets.download.data_dl_destination`) and download only when the store lacks one of them; members are linked all-or-nothing, so a partial deposit never leaves a half-extracted tree (by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Huebner2017`, :class:`moabb.datasets.Huebner2018`, :class:`moabb.datasets.Liu2024` and :class:`moabb.datasets.Sosulski2019` no longer download the Zenodo ``subjectXX.zip`` / figshare ``edffile.zip`` / FreiDok archive when NEMAR (``nm000199``, ``nm000195``, ``nm000158``, ``nm000266``) or an earlier extraction already holds the files they read: ``data_path`` now looks for the extracted subject directory (Huebner, Sosulski2019) or EDF (Liu2024) first, through :func:`moabb.datasets.download.fill_from_store` and the new :func:`moabb.datasets.download.fill_tree_from_store`, which places a whole extracted directory from the store and refuses one whose BrainVision/EEGLAB headers name files the store lacks. Liu2024 now extracts only the archive members not on disk yet, so a later extraction does not write through the links into the NEMAR store, and Sosulski2019 extracts the archive again when a subject's inner ZIP is missing instead of whenever ``extracted/`` is absent (:gh:`1293` by `Bruno Aristimunha`_).
- :class:`~moabb.datasets.Nieto2022` and :class:`~moabb.datasets.TrianaGuzman2024` declared their NEMAR raw mirrors (``on003626``, ``on005342``) but always downloaded from OpenNeuro's S3 bucket; like the other OpenNeuro loaders they now read the mirror first under the ``"auto"`` and ``"nemar"`` providers and keep OpenNeuro as the fallback and for ``"upstream"`` (by `Bruno Aristimunha`_).
- :class:`~moabb.datasets.Chailloux2020`, :class:`~moabb.datasets.Nieto2022` and :class:`~moabb.datasets.TrianaGuzman2024` declared their NEMAR raw mirrors (``on003190``, ``on003626``, ``on005342``) but always downloaded from OpenNeuro's S3 bucket; like the other OpenNeuro loaders they now read the mirror first under the ``"auto"`` and ``"nemar"`` providers and keep OpenNeuro as the fallback and for ``"upstream"`` (by `Bruno Aristimunha`_).
- :class:`moabb.datasets.HefmiIch2025` and :class:`moabb.datasets.AguileraRodriguez2025` read what their NEMAR deposits (``nm000347``, ``nm000174``) hold instead of asking figshare/Mendeley again. HefmiIch2025 fetched its figshare file list with a bare ``requests.get`` on ``api.figshare.com``; it now caches it as ``figshare_filelist_28955456.json`` (like the MAMEM loaders), takes it from the deposit's ``sourcedata/`` when present, else from :func:`moabb.datasets.download.fs_get_file_list`, and downloads each epoch file under its local name so the store serves it. The URL lookup of :func:`moabb.datasets.download.data_dl` also accepts a stored file that only adds an extension to an extension-less URL name (exactly one candidate, two or more path segments): the AguileraRodriguez2025 deposit keeps Mendeley's ``<uuid>/file_downloaded`` as ``file_downloaded.edf``/``.xdf`` (:gh:`1295` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Peterson2020` loads again with the default ``"auto"`` download provider: the NEMAR mirror (``on003810``) ships the BIDS ``events.tsv`` sidecars, so ``read_raw_bids`` replaced the EDF's ``OVTK_GDF_Right``/``OVTK_GDF_Tongue`` annotations with the sidecar values ``7``/``9`` and every load stopped with ``ValueError: Could not find any of the events you specified``. Both codings now map to ``motor_imagery``/``rest`` (by `Bruno Aristimunha`_).
- Fix every :class:`moabb.datasets.Thapa2025` load failing with "The header file must be given to read the data, not a file with extension '.eeg'": ``data_path`` listed the runs with :func:`mne_bids.find_matching_paths` without an extension filter, so it returned each run's ``_eeg.eeg`` and ``_eeg.vmrk`` beside its ``_eeg.vhdr`` and ``read_raw_brainvision`` was handed the binary file. It now returns the ``.vhdr`` headers only; this affected both the Figshare archive and the NEMAR ``nm000324`` copy (:gh:`1292` by `Bruno Aristimunha`_).
- With the default ``"auto"`` download provider, 28 datasets whose loader caches files under names their download URLs do not carry no longer re-download from the upstream host what NEMAR already served: NEMAR deposits are snapshots of the loader's own cache (extracted archives, files named after figshare/Dataverse/Mendeley ids), which the URL-tail lookup of :func:`moabb.datasets.download.data_dl` cannot match. With the new class attribute ``nemar_seed_cache = True``, :meth:`~moabb.datasets.base.BaseDataset.get_data` links the subject's prefetched store files into the loader cache at the location the deposit's provenance records (``upstream_cache_root``), using the new :func:`moabb.datasets.download.seed_loader_cache`; recordings whose headers name files the deposit lacks (BrainVision, EEGLAB, Curry) are not placed. Seeding is opt-in because a loader that skips its download once anything is cached would load less data from an incomplete deposit (seen for Lee2021Mobile and BI2013a); it is enabled for the loaders an audit of every ``nemar_id`` verified to load the same runs from NEMAR alone: Batista2022, Beetl2021_A/B, Farabbi2020, GuttmannFlury2025_ME/MI/P300, Han2024Fatigue, Jia2019, Kaya2018, Liu2020BETA, Liu2022EldBETA, Ma2020, MILimbEEG, Mainsah2025 (all studies; the EDF list still comes from PhysioNet's ``SHA256SUMS.txt``), Nguyen2017_S/SL, Ortiz2023, PoloHortiguela2025, Pressel2016, RomaniBF2025ERP, Rozado2015, Simoes2020, Speier2017, Wairagkar2018, Wang2021Combined, Zhang2017 and Zuo2025 (by `Bruno Aristimunha`_).
- Enable ``nemar_seed_cache`` for :class:`moabb.datasets.NETBCI2026`, :class:`moabb.datasets.NeBULA2025`, :class:`moabb.datasets.Kodera2023`, :class:`moabb.datasets.IMUMIA2026`, :class:`moabb.datasets.MAMEM1`, :class:`moabb.datasets.MAMEM2`, :class:`moabb.datasets.MAMEM3`, :class:`moabb.datasets.Kojima2024A`, :class:`moabb.datasets.Kojima2024B` and :class:`moabb.datasets.Thapa2025`, so with the default ``"auto"`` provider they load from NEMAR alone instead of fetching the archive, figshare file list or Dataverse export again. Their deposits were completed for every subject (BrainVision ``.eeg``/``.vmrk``, Curry ``.cdt.dpa``/``.ceo``, the figshare file lists and the Dataverse export added to ``sourcedata/``), checked against the loaders' subject lists and, for archives, against the upstream archive listing. :class:`moabb.datasets.IMUMIA2026` now picks a subject's ``.cdt`` by the subject-position field of its name instead of by its rank in the task folder, which picked another participant's file (or failed) when the cache holds only some subjects (:gh:`1296` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Thielen2021` and :class:`moabb.datasets.Kaneshiro2015` no longer contact their upstream host for files the NEMAR store holds: the URL lookup of :func:`moabb.datasets.download.data_dl` probes four trailing URL segments instead of three (the Thielen2021 deposit ``nm000214`` keeps ``offline/sub-NN/block_k/<file>``), and Kaneshiro2015 skips its truncation check (a ``Range`` request to stacks.stanford.edu on every load) for a file the size of the store copy (``nm000263``) (:gh:`1302` by `Bruno Aristimunha`_).
- Enable ``nemar_seed_cache`` for :class:`moabb.datasets.GuttmannFlury2025_SSVEP`, :class:`moabb.datasets.Nguyen2017_L`, :class:`moabb.datasets.Zhang2025` and :class:`moabb.datasets.Zheng2020`, so with the default ``"auto"`` provider they load from NEMAR alone instead of downloading the Zenodo per-subject ZIP or the figshare files again. Their loaders check their own cache before downloading, and their deposits (``nm000310``, ``nm000252``, ``nm000211``, ``nm000205``) hold every file they read for every subject (checked against the loaders' subject and session lists). Zheng2020's manifest records no subject, so its first load seeds every group (:gh:`1299` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Leelakittisin2025`, :class:`moabb.datasets.MOVING2024`, :class:`moabb.datasets.Perdikis2018` and :class:`moabb.datasets.Shin2022` no longer download their archive (Zenodo ``v1_raw_SNN.zip``, ``edf.rar``, the pilot ``.tar.gz``; the figshare ZIP) when NEMAR (``nm000330``, ``nm000293``, ``nm000307``, ``nm000315``) or an earlier extraction already holds the subject: ``data_path`` looks for the extracted subject first and places it from the store with :func:`moabb.datasets.download.fill_tree_from_store`. The new :func:`moabb.datasets.download.store_glob` finds Shin2022's date-named subject directory in the store (:gh:`1300` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.MIMED2024`, :class:`moabb.datasets.Weibo2014`, :class:`moabb.datasets.Shin2017A` and :class:`moabb.datasets.Shin2017B` take the subject's files from their NEMAR deposits (``nm000296``, ``nm000146``, ``nm000267``, ``nm000268``) with :func:`moabb.datasets.download.fill_from_store` before downloading the Mendeley/Dataverse/TU Berlin archive (Shin2017 only with ``accept=True``, as for the download). MIMED2024 now downloads whenever the subject's files are absent instead of only when the ``Motor Imagery`` directory is, and :func:`moabb.datasets.utils.download_and_extract_subject_zip` gained ``skip_existing`` so that extraction never writes through a link into the store (:gh:`1301` by `Bruno Aristimunha`_).
- A NEMAR ``sourcedata_provenance.json`` entry can now name several subjects, as ``"subjects": [...]`` (or a list in ``"subject"``): the file belongs to the per-subject prefetch, local check and cache seeding of each listed subject. :class:`moabb.datasets.Zheng2020` needs it: every ``G{g}/G{g}D{1,2}.mat`` holds both members of pair ``g`` (subjects ``2g-1`` and ``2g``), so its deposit ``nm000205``, which records no subject, is fetched whole (14 files, 7.1 GB) for any subject; with ``subjects`` per file a subject fetches its pair's two files. Deposits write ``subjects`` and leave ``subject`` out of those entries: releases up to 1.7.2 read only ``subject`` and keep fetching such a deposit whole, whereas a list in ``subject`` (or ``subject: null`` everywhere) would match no subject there and fail the NEMAR fetch (:gh:`1306` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Liu2024` no longer loads subjects 5, 15 and 49 by default: their released files are derived from the recordings of subjects 4, 11 and 47 (EDF of sub-05 bit-identical to sub-04; raw MAT files equal to the partner's recording minus uniform noise), while ``participants.tsv`` lists them as different patients, so keeping them leaked one subject's EEG across cross-subject folds. The dataset now exposes 47 subjects; ``include_derived_subjects=True`` restores all 50 released IDs with a warning. Scores computed on all 50 subjects are not comparable with the new default (:gh:`1248` by `Bruno Aristimunha`_).
- Follow-ups from the review of :gh:`1257`-:gh:`1270`: :func:`moabb.benchmark` lets the evaluation auto-select datasets when no ``include_datasets``/``exclude_datasets`` is given, so its default run no longer warns about filtered datasets (:gh:`862`), and "No datasets left" now lists the reasons; the weekly scheduled link check no longer accepts 5xx answers, so a host that stays down is reported; the PhysioNet S3 mirror is skipped for the rest of the process after its first failure instead of warning and timing out once per file (:gh:`1245`); a metadata-aware ``cv_class`` now rejects a ``groups`` argument it would silently ignore, and the CrossSession limitation is documented (:gh:`1104`); a Zhou2020 file that does not match the channel layout raises instead of being skipped (:gh:`1120`); the Rozado2015 unit check accepts common spellings of microvolts (:gh:`1070`); ``Lioi2020_XP2.nemar_subject_template`` is read-only and a missing mapping key names the expected key type (:gh:`1098`); the ``process()`` Notes state that saving finished subjects is best effort with ``n_jobs > 1`` (:gh:`419`) (by `Bruno Aristimunha`_).
- With ``optuna=True``, ROC-AUC scoring failed with ``AttributeError: ... has no attribute 'decision_function'`` for classifiers that only provide ``predict_proba`` (skorch/braindecode nets, ``GaussianNB``, ...): optuna-integration's ``OptunaSearchCV`` defines ``decision_function`` unconditionally, so scikit-learn's scorer picked it. ``OptunaSearchCVClassifier`` now exposes it only when the underlying estimator has it, as scikit-learn's ``BaseSearchCV`` does (:gh:`1251` by `Bruno Aristimunha`_).
- Hyper-parameter search failed with multi-metric paradigm scorers: a list of metric names (``scorer=["accuracy", "balanced_accuracy"]``) reached ``GridSearchCV`` with ``refit=True`` (scikit-learn requires a metric name), and with ``optuna=True`` every trial failed with ``KeyError: 'test_score'`` because ``OptunaSearchCV`` takes a single scorer. Grid search now refits on the primary (first) metric and Optuna optimises it; all metrics are still reported on the outer folds (:gh:`1252` by `Bruno Aristimunha`_).
- :class:`~moabb.evaluations.splitters.LearningCurveSplitter` with ``policy='ratio'`` took an unstratified prefix of the shuffled training pool, so small subsets often missed classes: splits were skipped with a warning, or fitting crashed with ``y contains previously unseen labels`` when a test class was absent from training (multi-class MI, SSVEP). Ratio subsets are now prefixes of a class-interleaved ordering of the same pool: sizes, nesting across sizes and per-permutation randomness are unchanged, and every class is present as soon as the subset holds at least one sample per class (:gh:`1253` by `Bruno Aristimunha`_).
- Saving a fold model (``save_model=True``) for a hyper-parameter search (``GridSearchCV`` / Optuna) over a torch (skorch/braindecode) pipeline pickled the whole search object with the live network instead of using the torch-aware path used for unwrapped pipelines. :func:`moabb.evaluations.utils._save_model_cv` now saves the search's ``best_estimator_`` like an unwrapped pipeline (``save_params`` for the net) and writes ``best_params_<fold>.json``; searches over non-torch pipelines are saved as before (:gh:`1256` by `Bruno Aristimunha`_).
- :func:`moabb.benchmark` matched ``include_datasets`` given as dataset objects by code but then evaluated the paradigm's freshly constructed default instances, silently dropping the caller's constructor arguments (e.g. ``Shin2017A(accept=True)`` still failed with the licence error, subject restrictions were ignored). The caller's instances are now used (:gh:`1254` by `Bruno Aristimunha`_).
- :func:`moabb.benchmark` chose the epochs branch (``return_epochs=True, mne_labels=True``) by pipeline *name*, so SSVEP template classifiers (:class:`~moabb.pipelines.classification.SSVEP_TRCA`, :class:`~moabb.pipelines.classification.SSVEP_CCA`, ...) in a config named e.g. ``TRCA`` instead of ``TRCA-SSVEP`` still received epochs but with label-encoded integers, which they read as stimulus frequencies: no error, chance-level scores (Wang2016 TRCA 0.04 instead of 0.81 on subject 1). Routing now also uses the estimator type (:func:`~moabb.evaluations.utils._pipeline_requires_epochs`) (:gh:`1255` by `Bruno Aristimunha`_).
- :func:`moabb.pipelines.utils.parse_pipelines_from_directory` (and :func:`moabb.benchmark`) ran every ``.py`` pipeline config as a module named ``custom`` that was not registered in ``sys.modules``, so a function or class defined in the config could not be pickled: ``save_model=True`` failed with ``PicklingError: Can't pickle <function _zscore ...>: import of module 'custom' failed`` for e.g. a ``FunctionTransformer(_zscore)``, as did ``pickle.dumps`` of the parsed pipeline. Each config now runs as its own module, registered under a name derived from its path (``moabb_pipeline_config_<file name>_<hash>``), so configs sharing a file name in different directories do not collide, and parsing the same file first lets another Python session unpickle the saved models. Worker processes (``n_jobs > 1``) cannot import such a module: they still receive its objects by value, and ``save_model`` now falls back to cloudpickle when pickle cannot store an object by reference, so models saved in workers (where the same ``PicklingError`` was raised) are written too and load with :func:`pickle.load` (:gh:`1309` by `Bruno Aristimunha`_).
- Models saved with ``save_model=True`` could not be loaded: after each fit, the evaluations mark every step that has no ``__sklearn_is_fitted__`` (e.g. ``LinearDiscriminantAnalysis``, ``SVC``, ``StandardScaler``, pyRiemann's ``CSP``, ``TangentSpace`` and ``MDM``; ``Pipeline``, ``FunctionTransformer`` and pyRiemann's ``Covariances`` define it) with a method bound to a local function, which pickle stores as ``getattr(step, '_sklearn_is_fitted_true')``, so ``pickle.load`` of ``fitted_model_<fold>.pkl`` raised ``AttributeError: ... has no attribute '_sklearn_is_fitted_true'``. The marker is now a module-level function, and the saved files load (:gh:`1309` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Hinss2021` building its recording at a hard-coded 500 Hz
  from EEGLAB files that hold 2 s epochs at 250 Hz: every time span was halved and
  every frequency doubled, so each "2 s" trial covered two released epochs (4 s), and
  each event sat one sample after its epoch's start, which dropped the last trial of
  every session in MOABB and braindecode. The sampling rate is now read from the files,
  events mark the first sample of each epoch, and ``interval`` is ``[0, 1.996]`` so a
  trial is exactly one released epoch. Hinss2021 scores computed before this fix used time-compressed data: delete cached epochs and results and re-run (:gh:`663` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Zhou2020` S-subjects (1-12) loading as ``EEG1``..``EEG41``
  without a montage. The loader took the first 41 of the 45 data columns of the NPZ
  ``signal`` array as EEG, so hEOG/vEOG and the M1/M2 mastoids were served as EEG and
  POz, PO4, Oz and F6 were dropped. Channel names now come from the authors'
  ``readme_MIdataset.docx`` and ``MI_dataset.py`` on the original IEEE DataPort deposit
  (doi:10.21227/f1c7-7x89): columns 0-25 are the 26 shared fronto-central channels,
  26-27 hEOG/vEOG, 28-29 M1/M2 and 30-44 F5, AF3, AF4, P5-P6, PO3, POz, PO4, Oz, F6,
  a placement confirmed against the recordings' correlation structure. Both cohorts get
  the ``colin27_1005`` montage; EOG (``eog``) and mastoids (``misc``) are kept only
  with ``return_all_modalities``. Results and cached epochs computed before this fix used the wrong channels: delete them and re-run (:gh:`1120` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Zhou2020` crashing every paradigm and evaluation that loads S- and A-subjects together: since :gh:`1120` the S-subjects (1-12) returned 41 EEG channels and the A-subjects (13-20) 26, so ``MotorImagery().get_data(Zhou2020())``, ``WithinSessionEvaluation`` and ``CrossSubjectEvaluation`` stopped in ``np.concatenate`` ("along dimension 1, the array at index 0 has size 41 and the array at index 2 has size 26"). By default all 20 subjects now return the 26 channels both cohorts share (plus hEOG/vEOG with ``return_all_modalities``). The new ``cohort`` option selects one group with its full montage: ``cohort="S"`` returns subjects 1-12 with all 41 EEG channels (and the M1/M2 mastoids with ``return_all_modalities``), ``cohort="A"`` subjects 13-20; subject numbers stay 1-20 and asking a cohort for a subject of the other one raises a ``ValueError``. Each option has its own code (``Zhou2020``, ``Zhou-s2020``, ``Zhou-a2020``) and ``METADATA``, so caches and results never mix channel sets; downloads are shared. Cached ``Zhou2020`` epochs of S-subjects computed with the 41-channel layout must be deleted and recomputed (:gh:`1275` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Beetl2021_A` and :class:`moabb.datasets.Beetl2021_B`
  annotating the final phase's test run with the training runs' four-class map.
  ``final_MI_label.txt`` holds the competition's three-class labels, whose class 2
  is "other" (right hand or feet for A, feet or rest for B; 100 of each subject's
  200 test trials), so those trials were served as ``right_hand`` (A) or ``feet``
  (B). The test run now has its own map and the merged class is a separate event,
  ``right_hand_or_feet`` / ``feet_or_rest``, listed last in ``event_id``; pass
  ``events`` to select the four training classes or the competition's three. The
  leaderboard phase, whose test labels were never released, now serves its training
  run only instead of slices of the final-phase label file. ``interval`` stops one
  sample before 4 s, so MNE's inclusive ``tmax`` no longer drops the last trial of
  every run (300 instead of 298 trials per dataset-A subject). Synthetic regression
  tests cover the maps, the paradigm selection, the leaderboard phase and the trial
  count (:gh:`1241` by `Bhargav Kowshik`_).
- Warn that :class:`moabb.datasets.Han2024Fatigue` session ``'1'`` (fatigue) trial labels
  are unreliable: the fatigue MAT blocks do not store trials in the documented
  target order — single-trial SSVEP scoring against the loader-assigned labels
  sits at the 1/16 chance level while training-session labels verify at
  0.70-0.87 accuracy, and per-block one-to-one assignments show no fixed
  permutation, so the intended order must come from the authors' acquisition
  logs. The loader now emits a ``UserWarning`` when the fatigue session is
  loaded, documents the caveat, and keeps both sessions loadable; the
  training-session event order is regression-tested (:gh:`1238` by `LiQing`_).
- Fix :class:`moabb.datasets.MIND2026` download 404ing immediately on every fresh fetch: the loader hardcoded ScienceDB's ``getZipFile?...&version=V3`` endpoint, which ScienceDB has since removed (``HEAD`` -> 404). ``version=V4`` is the current replacement and was confirmed live with an exact byte-count match to this loader's own ~74 GB docstring estimate (``HEAD`` -> 200, ``content-length: 74409645600``). No other behavior changes; the synthetic regression test is unaffected since it never hits the network (by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Lenaig2026`'s ``data_path()`` raising
  ``FileNotFoundError: Some data files are missing.`` on every subject: it
  hard-coded an ``EEG_24Chan_AudioStim/`` wrapper directory for the extracted
  RAR, but the current Zenodo v2 archive (record ``21156618``) extracts
  ``EXP1/``/``EXP2/`` directly at the root -- confirmed by direct inspection
  on Voyager (``find ... -iname '*EEG_24Chan*'`` only finds the ``.rar``
  itself). ``data_path()`` now locates each run's file with a recursive glob
  that matches either layout, without changing which events/labels are read
  (:gh:`1225` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Schrag2026Pediatric` crashing
  ``convert_to_bids()`` with ``ValueError: Raw object must have annotations
  to be saved in BIDS format`` on subject 1's personalized-stimulus game run:
  the loader's own documented policy of dropping all trial labels when a
  run's ``Trial Started`` marker count drifts more than 10%% from its
  movements-CSV row count (true for that run, 15%% drift) produced a
  zero-annotation ``Raw``, which ``bids_interface``'s writer then rejected.
  ``_get_single_subject_data`` now skips a run that ends up with zero
  events instead of returning it, logging a warning that names the subject
  and run; the docstring documents this (:gh:`1225` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Lenaig2026` crashing ``convert_to_bids()`` with
  ``AttributeError: 'int' object has no attribute 'items'``:
  ``METADATA.experiment.trials_per_class`` was a bare int (``10``) instead
  of the ``Dict[str, int]`` the schema declares, and
  ``bids_interface._build_readme`` unconditionally calls
  ``_format_dict()`` on it. Now a per-class dict (``{"Stimulus": 10,
  "Silence": 10}``), matching the documented 10 repetitions per condition
  (:gh:`1225` by `Bruno Aristimunha`_).
- Fix :func:`moabb.datasets.Dataset.convert_to_bids` aborting the whole
  multi-subject convert when exactly one subject raises
  ``FileNotFoundError`` (a loader's own "nothing to write for this subject"
  signal, e.g. :class:`moabb.datasets.Schrag2026Pediatric` subject 16's
  single game run being dropped entirely by the >10%% drift policy): every
  subject after the one that raised was previously silently skipped as
  well. The per-subject loop now catches ``FileNotFoundError``, logs a
  warning naming the subject, and continues converting the rest
  (:gh:`1225` by `Bruno Aristimunha`_).
- Keep :class:`moabb.evaluations.CrossSubjectEvaluation` result provenance subject-specific when a grouped cross-validation fold holds out multiple subjects at once. The estimator is still fitted once per fold, while scores, cache identities, and saved-model paths are emitted per held-out subject and session instead of assigning the whole fold to its first subject (by `lindicaphxag-tech`_).
- Fix :func:`moabb.datasets.Dataset.convert_to_bids` crashing on datasets whose
  MOABB run-label suffix is literally ``"calibration"`` or ``"crosstalk"``
  (Wang2025, Leeuwis2021, Brandl2020, Romani_BF2025_ERP). After the ``acq-``
  switch (:gh:`1217`), those descriptions collided with ``mne-bids``' reserved
  ``acq-calibration`` / ``acq-crosstalk`` MEG fine-calibration/crosstalk
  magic strings (which require ``task=None``) and raised
  ``ValueError: task must be None if the acquisition is "calibration" or
  "crosstalk"``. ``run_moabb_to_bids`` now rewrites the two reserved tokens
  to short aliases (``"calib"``/``"xtalk"``) and ``run_bids_to_moabb`` inverts
  the mapping, keeping the round trip exact for every run label currently
  emitted on develop and preserving the legacy ``recording-`` read fallback
  (:gh:`1218` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.MILimbEEG` convert aborting on subjects S4 and
  S7 with ``ValueError: Expected a complete four-second stored trial``. A
  dataset-wide scan of all 3719 motor-imagery CSVs confirms every file has
  exactly 500 data rows; 124 files (62 per subject across S4 and S7) start
  with a Mendeley v2 header variant whose first field is literally ``NaN``
  (``NaN,0,1,...,15``) instead of empty. ``float("NaN")`` succeeds, so the
  previous first-line sniff mis-flagged them as header-less and pandas kept
  the extra row. ``_read_trial`` now also treats a first line with a
  NaN-or-empty leading cell and sequential column-index remainder as a
  header; a synthetic regression covers both the NaN variant and the empty
  variant and short trials remain a hard error (no silent zero-pad)
  (:gh:`1218` by `Bruno Aristimunha`_).
- Fix :func:`moabb.datasets.Dataset.convert_to_bids` producing files the official
  bids-validator (``@bids/validator`` v2) rejects. ``_build_sidecar_enrichment``
  now wraps string or flat-dict ``acq.filters`` so every top-level value of
  ``HardwareFilters`` is an object (schema requires objects, or the exact string
  ``"n/a"``), fixing ``JSON_SCHEMA_VALIDATION_ERROR``. ``run_moabb_to_bids`` now
  stores the MOABB run-label description (e.g. the ``feedback1`` in ``"1feedback1"``)
  in the ``acquisition`` (``acq-``) entity instead of ``recording`` (``rec-``),
  which is not valid for ``_eeg``/``_events``/``_channels`` files and raised
  ``ALL_FILENAME_RULES_HAVE_ISSUES``. ``run_bids_to_moabb`` still accepts the
  legacy ``rec-`` entity so existing MOABB caches keep reading back to the same
  run label (:gh:`1217` by `Bruno Aristimunha`_).
- Keep :class:`moabb.evaluations.CrossSessionEvaluation` result provenance
  session-specific when a custom cross-validator holds out more than one recording
  session in the same fold. The estimator is still fitted once per fold, but each
  held-out session is scored and stored separately, matching the evaluation's
  session-level result contract in both the flattened and legacy execution paths
  (by `lindicaphxag-tech`_).
- Fix metadata-aware splitters collapsing distinct compound groups when column values contain the ``-`` separator. Multi-column group identities now use a canonical collision-free encoding, preserving the intended cross-validation and leakage boundary (by `lindicaphxag-tech`_).
- Make :func:`moabb.analysis.chance_level.chance_by_chance` independent of result-row order when test-fold sizes vary: dataset-level adjusted thresholds now take the strictest exact-binomial cutoff across the fold sizes actually present (the cutoff is discrete and not strictly monotone in fold size), while inconsistent class counts are rejected (by `lindicaphxag-tech`_).
- Fix ``SSVEP_TRCA`` trial centering: the inter-trial covariance step subtracted the mean across channels at each sample instead of each channel's mean over time, and did it in place on the filterbank data it received, which also fed ``Q`` and the class templates. Centering is now per channel over time, on a copy (:gh:`1183` by `Arthur031221`_).
- Use ``gmean`` in TRCA and TRCSP for compatibility with pyRiemann 0.12 and 0.13, and pass the TRCSP mean metric by keyword (by `Bruno Aristimunha`_).
- Fix the ``-e``/``--evaluations`` flag of ``python -m moabb.run``, which used ``type=list`` and so split its value into single characters: ``-e WithinSession`` reached :func:`moabb.benchmark` as ``['W', 'i', 't', ...]`` and raised ``KeyError: 'W'``. It now takes one or more evaluation names, space separated (by `Iain`_)
- Fix the two install pages asking for optional extras MOABB does not have: the pip install page gave ``pip install moabb[deepleaning,carbonemission,docs]``, which is missing the ``r`` of ``deeplearning``, and pip only warns about an unrecognised extra, so following that page left ``braindecode`` uninstalled. The from-sources page asked for ``external``, removed in 1.2.0 (by `Iain`_).
- Fix evaluations passing NumPy arrays instead of :class:`mne.Epochs` to :class:`moabb.pipelines.classification.SSVEP_itCCA` and :class:`moabb.pipelines.classification.SSVEP_eCCA`, whose ``fit`` then raised ``ValueError: X should be an MNE Epochs object.`` The check that switches an evaluation to epochs only listed ``SSVEP_CCA``, ``SSVEP_TRCA`` and ``SSVEP_MsetCCA`` (by `Arthur031221`_)
- Fix :func:`moabb.analysis.meta_analysis.compute_pvals_wilcoxon` reporting the wrong tail when the sign of the mean paired difference disagrees with the signed-rank statistic: the one-tailed p-value is now taken directly from ``scipy.stats.wilcoxon(..., alternative="greater")`` instead of halving the two-sided value and choosing the side from the mean (:gh:`1177` by `Azra Bano`_)
- Fix equation formatting in :func:`moabb.analysis.meta_analysis.compute_pvals_corrected_ttest` and the surrounding docstrings so Sphinx renders the Nadeau & Bengio variance correction and :math:`n_2/n_1` ratio instead of raw ``\frac`` source (:gh:`1204` by `Quentin Barthelemy`_).
- Resample the 600 Hz recordings of subject ``zdvm`` (bases 2, 3, 5 and 7) in :class:`moabb.datasets.MartinezCagigal2023Pary` to the declared 256 Hz on load, fixing the ``ValueError`` raised when the ``CVEP`` paradigm concatenated the 601-sample epochs of those sessions with the 257-sample epochs of every other recording (:gh:`1201` by `LiQing`_)
- Read and write the BIDS JSON sidecars and the electrodes TSV in ``bids_interface`` as UTF-8, the encoding ``mne_bids`` writes them in, completing :gh:`1059`. On Windows the locale codepage was used, so adding ``PublicationYear`` to a ``dataset_description.json`` with non-ASCII author names wrote them back garbled, or raised ``UnicodeDecodeError`` (:gh:`1231` by `Rızgar Ozan`_)
- Document why :class:`moabb.datasets.BNCI2015_003` subjects 1 and 2 have a 1:35 ``Target``/``NonTarget`` ratio (150 / 5250 epochs) instead of the 1:5 of subjects 3-10 (300 / 1500): ``s1.mat`` and ``s2.mat`` were recorded with the single-character speller (36 flash codes, one target), the others with the row/column speller (12 flash codes, two targets). The loader returns every flash in the released files; the counts come from the data, not from event decoding (:gh:`274` by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Rozado2015` returning a trigger channel as ``Fp1`` and EEG 32 times too small. Channel 0 of the 57-channel BioSemi XDF stream is ``Trig1``, but the loader took the first 32 channels by position, so ``Fp1`` held the trigger code, every other label was shifted by one electrode and ``Cz`` was dropped; it also scaled the stream's microvolt values as raw ADC counts (31.25 nV) instead of 1e-6. The scalp channels are now picked by their stream label and scaled from the declared microvolts; the median absolute 8-30 Hz epoch amplitude goes from 0.11 uV to 3.5 uV (median over the 30 subjects); the docstring also flags the two noisy subjects (10, 15) and the two 75-trial subjects (16, 18) (:gh:`1070` by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Rozado2015` returning a trigger channel as ``Fp1`` and EEG 32 times too small. Channel 0 of the 57-channel BioSemi XDF stream is ``Trig1``, but the loader took the first 32 channels by position, so ``Fp1`` held the trigger code, every other label was shifted by one electrode and ``Cz`` was dropped; it also scaled the stream's microvolt values as raw ADC counts (31.25 nV) instead of 1e-6. The scalp channels are now picked by their stream label and scaled from the declared microvolts; the median absolute 8-30 Hz epoch amplitude goes from 0.11 uV to 3.5 uV (median over the 30 subjects); the docstring also flags the two noisy subjects (10, 15) and the two 75-trial subjects (16, 18). Delete cached epochs and results computed before this fix and re-run (:gh:`1070` by `Bruno Aristimunha`_)
- Fix the log record :class:`moabb.datasets.EPFLP300` writes when it unzips a subject archive: ``logger.info("unzip", path_zip)`` passed the path without a ``%s`` placeholder, so formatting the record raised ``TypeError: not all arguments converted during string formatting``. Stock handlers only print that error, but any handler that formats records strictly, such as one that re-raises formatting errors, made ``get_data`` fail (:gh:`1298` by `Bruno Aristimunha`_).
- Document in :class:`moabb.datasets.EPFLP300` that subject 3's sessions ``"0"`` and ``"1"`` store T7 and T8 as copies of the mastoid channels MA1 and MA2, so that after the mastoid reference T7 is the opposite of T8 and the 32 EEG channels have rank 31: covariance estimators without shrinkage (e.g. ``xdawn_estimator="scm"`` of ``XdawnCovariances``, as in ``pipelines/XdawnCov_MDM.yml``) fail there with a ``LinAlgError`` (:gh:`1311` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.Zhou2016` now reads its BIDS release from NEMAR (``nm000115``) under the default ``"auto"`` download provider instead of always downloading the Zenodo ``sub-N.zip`` archives: the deposit has no ``sourcedata/``, so the base class asked NEMAR for it, failed, and fell back to Zenodo on every load. The deposit holds the same EDF, ``events.tsv``, ``channels.tsv`` and ``electrodes.tsv`` files as the archives (without their ``desc-<hash>`` entity); loading subjects 1 and 2 from each source gives identical raw data, annotations, channels, epochs, labels and metadata. A subject already fetched loads without a request; ``"upstream"`` keeps the Zenodo path, and under ``"auto"`` a NEMAR failure falls back to Zenodo with a warning (:gh:`1303` by `Bruno Aristimunha`_).
- Fix epochs of one dataset coming out with different numbers of samples when its subjects were recorded at different sampling rates and the paradigm resamples. MOABB resamples the epochs, and MNE gives ``round(n_times * new_sfreq / native_sfreq)`` samples, so a 0-3 s epoch has 601 samples at 200 Hz when it was recorded at 160 Hz (481 samples) but 602 when it was recorded at 128 Hz (385 samples), the last one at 3.005 s, after ``tmax``; any call that stacked such subjects (``get_data`` over several subjects, :class:`~moabb.evaluations.CrossSubjectEvaluation`) stopped in ``np.concatenate``. Resampled epochs now keep at most the number of samples :class:`mne.Epochs` gives for the window at the new rate (601 here), and a call whose recordings still differ by a sample (downsampling by more than a factor of two rounds the length down, e.g. 769 samples at 256 Hz give 384 at 128 Hz against 385 from 250 Hz) cuts every epoch to the shortest length; nothing is padded. Data at a single native rate are unchanged unless resampling placed samples after ``tmax`` (e.g. 128 Hz resampled to 200 Hz), which are now dropped. The resample step is part of the cache key, so cached epochs and arrays of resampled data are recomputed once (:gh:`1308` by `Bruno Aristimunha`_).
- :class:`moabb.datasets.ErpCore2021` (all seven components) now reads its recordings from NEMAR (``nm000132``) under the default ``"auto"`` download provider instead of always downloading them from OSF: the deposit has no ``sourcedata/``, so the base class asked NEMAR for it, failed, and fell back to OSF on every load. ``nm000132`` is the ERP CORE BIDS dataset itself, one dataset whose components are the ``task-`` entity; each class now downloads its subject's files of its task (ERN and LRP share ``task-flankers``) plus the subject's ``electrodes.tsv`` and ``coordsystem.json`` into one store shared by the seven classes, ``MNE-erpcore2021-data/nm000132``. A recording already on disk, from NEMAR or from an earlier OSF download, loads without a request; ``"upstream"`` keeps the OSF path, and under ``"auto"`` a NEMAR failure falls back to OSF with a warning (:gh:`1304` by `Bruno Aristimunha`_).

Code health
~~~~~~~~~~~
- Share loader code across the new dataset PRs instead of private copies: :func:`~moabb.datasets.utils.download_and_extract_subject_zip` gains ``fname`` and ``redownload_corrupted`` (one warned re-download of a corrupted archive), :func:`~moabb.datasets.utils.rename_stimulus_codes` maps BrainVision ``Stimulus/S <n>`` markers to class labels, ``SetRawAnnotations`` keeps ``EDGE boundary`` markers, and the OpenNeuro raw-mirror mixin (``moabb.datasets._openneuro_mirror``) lives here once (:gh:`1200` by `Bruno Aristimunha`_).
- Modernise the BIDS layer on ``mne-bids>=0.20`` and drop MOABB workarounds it made obsolete: use :func:`mne_bids.find_matching_paths` with ``ignore_json=True`` and the public :meth:`mne_bids.BIDSPath.find_matching_sidecar` instead of a private helper, let :func:`mne_bids.write_raw_bids` serialise annotation extras into ``events.tsv`` and skip its README (``readme=False``) instead of patching both after writing, rely on mne-bids for the standard ``participants.json`` column descriptions, remove an obsolete EDF-conversion warning filter, and locate Thapa2025 files with ``find_matching_paths`` instead of probing every session/run pair (by `Bruno Aristimunha`_).
- Cap the Optuna search budget in the grid-search tests (``time_out=1``), which had doubled the ``Test`` workflow from about 23 to 47 minutes; the tests still exercise the Optuna path (:gh:`1321` proposed and measured by `Apoorva Garg`_, applied by `Bruno Aristimunha`_)
- The ``Test-braindecode`` workflow runs braindecode's MOABB tests (``-k moabb``) and its four MOABB examples instead of braindecode's whole test suite, whose memory use with ``-n auto`` stopped the 16 GB runner ("The runner has received a shutdown signal") (by `Bruno Aristimunha`_)

Version 1.7.1  (Stable - PyPi)
-------------------------------

Enhancements
~~~~~~~~~~~~
- None.

API changes
~~~~~~~~~~~
- None.

Requirements
~~~~~~~~~~~~
- None.

Bugs
~~~~
- Let the ``"auto"`` download provider fall back when ``nemar-py`` leaks an ``httpx.TransportError``, such as a proxy failure, so locally cached upstream data remains usable when NEMAR is unreachable (by `Bruno Aristimunha`_).

Code health
~~~~~~~~~~~
- None.

Version 1.7  (Stable - PyPi)
-----------------------------

Enhancements
~~~~~~~~~~~~
- Make :func:`moabb.analysis.plotting.dataset_bubble_plot` layouts reproducible by default and add a ``random_state`` parameter for controlled alternative layouts (:gh:`1168` by `Anna Sokolova`_).

API changes
~~~~~~~~~~~
- None.

Requirements
~~~~~~~~~~~~
- None.

Bugs
~~~~
- Let :meth:`moabb.datasets.base.BaseDataset.get_data` use a complete processing cache before prefetching NEMAR, so cached data remains available when NEMAR or the network is unavailable (by `Bruno Aristimunha`_).
- Load only the requested sessions when a complete raw, epoch, or array preprocessing cache is available. Resuming raw-to-raw preprocessing loads the cached samples so MNE can filter them (:gh:`1092` by `Bruno Aristimunha`_).

Code health
~~~~~~~~~~~
- None.

Version 1.6.1  (Stable - PyPi)
-------------------------------

Enhancements
~~~~~~~~~~~~
- None.

API changes
~~~~~~~~~~~
- :attr:`moabb.datasets.metadata.AcquisitionMetadata.n_channels` is derived from ``channel_types`` instead of stored beside it. The two could disagree, and for 34 of the 147 catalogued datasets they did -- the field was being used with two meanings, some counting EEG electrodes only and others every recorded channel. It now consistently means the total, which is what each dataset's own ``sensors`` list and ``test_n_channels_matches_raw_data`` (which counts every non-``stim`` channel) already assumed: :class:`moabb.datasets.Dreyer2023A`, for instance, reported 27 against its own 32 sensors and now reports 32. Passing ``n_channels=`` to the constructor is no longer accepted (by `Bruno Aristimunha`_).

Requirements
~~~~~~~~~~~~
- None.

Bugs
~~~~
- Point the monthly download job at ``moabb/tests/test_download.py``; it ran ``download.py``, a file that does not exist, so it collected nothing and has been failing every month while no ``@pytest.mark.download`` test executed anywhere in CI (by `Bruno Aristimunha`_).
- Stop importing moabb from restyling the caller's matplotlib. ``moabb.analysis.plotting`` applies a seaborn theme to the global ``rcParams`` when it is imported, and ``moabb/analysis/__init__.py`` imported it eagerly -- so ``import moabb.datasets`` alone changed ``font.family``, ``axes.grid`` and ``axes.spines.*`` for every figure the caller drew afterwards, values matplotlib reads at axes creation and a caller therefore cannot undo. The path was indirect: :mod:`moabb.datasets.bids_interface` imports ``moabb.analysis.results`` for ``get_digest``, which runs that ``__init__``. The plotting imports are now deferred to the functions that use them and to a module-level ``__getattr__`` for the three re-exported plotting helpers, so every public name still resolves and an explicit ``import moabb.analysis.plotting`` still applies the theme, leaving MOABB's own figures unchanged (by `Bruno Aristimunha`_).
- Type the seven non-EEG channels of :class:`moabb.datasets.BNCI2025_001` as ``misc``. ``read_raw_eeglab`` types anything it does not recognise as ``eeg``, so ``x``/``y``/``vx``/``vy``/``validity``/``targetPosX``/``targetPoxY`` -- the hand kinematics and the target position of the reaching task -- were picked as EEG by every paradigm and fed to classifiers as features, leaking the labels they encode. The declared ``n_channels`` (67) also disagreed with the dataset's own 60-electrode montage; it is now 71 with ``channel_types={"eeg": 60, "eog": 4, "misc": 7}``. Accuracies on this dataset will fall, which is the point (by `Bruno Aristimunha`_).
- Give :class:`moabb.datasets.Rodrigues2017` the montage :gh:`700` announced but never shipped, the same omission as :class:`moabb.datasets.Cattan2019_PHMD` below: both share the 16-electrode setup, both spelled ``Fc5``/``Fc6`` -- the only two names ``standard_1020`` cannot resolve -- and neither loader called ``set_montage``. Its ``METADATA`` also declared ``standard_1010``, which is not a montage MNE can build (by `Bruno Aristimunha`_).
- Give :class:`moabb.datasets.Cattan2019_PHMD` the montage :gh:`700` announced but never shipped: that PR fixed only the unit scaling, leaving the loader with no ``set_montage`` call at all. Its channel list also spelled the two frontal-central electrodes ``Fc5``/``Fc6``, the only two of its sixteen names that ``standard_1020`` cannot resolve; they are now ``FC5``/``FC6`` (by `Bruno Aristimunha`_).
- Correct :class:`moabb.datasets.Cattan2019_PHMD` ``interval`` from ``[0, 1]`` to ``[0, 60]``. Each marker starts a one-minute relaxation block -- as the dataset's own ``block_duration_s=60.0`` records -- but ``SetRawAnnotations`` derives annotation durations from ``interval``, so every block was annotated as lasting one second. ``interval[0]`` is unchanged, so onsets do not move (by `Bruno Aristimunha`_).
- Prefetch the NEMAR sourcedata store per subject rather than per dataset. The guard returned as soon as the store held anything, and the deposit's provenance manifest lands inside it, so a store holding only a manifest counted as complete. Presence is now settled per subject from the cached manifest, at no network cost: :func:`nemar.download` walks index, version, metadata and manifest before it consults ``trust_existing``, so a call with nothing to do is still four round-trips. Note that deposits whose manifest predates the ``subject`` field -- which is every deposit today -- are fetched as a whole tree, so for those the older whole-store rule was already right and is kept; the per-subject check matters once manifests record subjects, and today for a store left partial by an interrupted fetch (by `Bruno Aristimunha`_).

Code health
~~~~~~~~~~~
- None.

Version 1.6.0  (Stable - PyPi)
-------------------------------

Enhancements
~~~~~~~~~~~~
- Declare :attr:`nemar_id` for 15 datasets whose NEMAR deposits are now public, so :func:`moabb.set_download_provider` can serve them from NEMAR's ``sourcedata/`` instead of falling back to the upstream host (by `Bruno Aristimunha`_).
- Add :func:`moabb.analysis.meta_analysis.compute_pvals_corrected_ttest`, the Nadeau & Bengio corrected resampled t-test, for comparing pipelines evaluated with overlapping cross-validation resamples (e.g. within-session k-fold): the variance of the per-fold score differences is inflated by the test/train ratio :math:`n_2/n_1`, so the test does not inherit the optimistic variance of the naive resampled t-test (:gh:`1075` by `Azra Bano`_)
- Add cross-subject transfer learning to :class:`moabb.evaluations.CrossSubjectEvaluation` through an optional target-calibration slice. :class:`moabb.evaluations.splitters.CrossSubjectSplitter` gains ``calibration_size`` (the fraction of each held-out subject/session pair set aside for adaptation, in ``[0, 1]``) and ``calibration_labeled``; when ``calibration_size > 0`` each fold becomes ``(train, calibration, test)``. The calibration trials never enter the training fold - they are handed to the pipeline steps that opt in via ``set_fit_request`` (``X_target_unlabeled``, or ``X_target_labeled`` and ``y_target_labeled`` when ``calibration_labeled=True``, plus the per-trial ``subjects`` array), so train, calibration and test stay trial-disjoint. Named presets are available through the new :class:`moabb.evaluations.CrossSubjectMode` enum and the ``cs_mode`` argument, covering train-only, unlabeled target adaptation at 20 / 50 / 100 percent, and labeled target calibration at 20 / 50 percent; ``TRAIN_TRIALWISE`` additionally scores one target trial at a time, so a method cannot exploit statistics of the whole test block. Two examples are added under ``examples/how_to_benchmark/`` (:gh:`1093` by `Bruno Aristimunha`_ and `Anton Andreev`_)
- Add :class:`moabb.datasets.Wang2026`, one motor-imagery dataset from the Wang et al. 2026 sensory-guided joint-learning study. The release contains 39 globally unique participants: 31 in the primary randomized experiment (joint learning, n=15; BCI2000 control, n=8; tactile control, n=8) plus an independently recruited EEGNet-control cohort (n=8). A ``group`` filter preserves stable global IDs across the four cohort archives. The longitudinal protocol used online 1D and 2D cursor control with 62 EEG channels at 1000 Hz and four classes over at least four regular sessions plus a baseline. Bounded 8-MiB HTTP range read-ahead extracts one subject without downloading a complete 8.7--25.3 GB archive. Raw construction is explicitly disabled until the authors supply the physical units or gain/offset needed to convert released values to volts (:gh:`1126` by `Paul-Adrien Graignic`_ and `Bruno Aristimunha`_)
- Add :class:`moabb.datasets.Lenaig2026` - SSAEP-BCI data of 48 participants in response to a set of four auditory stimuli: a pure tone (used as a reference), cicada song and cat's purr, and brownian noise. EEG acquisition is performed using a 24-channel (international 10-20 system, passive electrodes, impedance maintained below 10 kΩ) at a sampling rate of 500 Hz. The stimuli are amplitude-modulated by a 40 Hz sinusoid and have a duration of 10 seconds. The experiment is conducted at two loudness levels (60 and 66 phons, diotic presentation), with 24 participants each. The measurement consists in one session of two 10-minute runs (separated by a 5-minute break), each including 50 trials (10 repetitions per condition). (:gh:`1121` by `Henrique Lefundes`_)
- Add :class:`moabb.datasets.Schrag2026Pediatric` — open-access pediatric SSVEP-BCI dataset (47 children aged 5-18, g.tec g.GAMMAsys + g.USBamp at 256 Hz, 16 channels) covering both an online 4-target SSVEP game (6.25 / 10 / 11.11 / 14.28 Hz) and an opt-in 12-stimulus personalization recording (4 contrasts x 3 sizes at 10 Hz). XDF + Unity markers; trial labels are derived from the matching ``Movements/`` CSV (live fbCCA classifier output). Single 1.2 GB zip on Zenodo (``10.5281/zenodo.19440997``) extracted per-subject on first use; the SSVEP game is exposed as two runs (standard and personal stimulus) of a single session (by `Bruno Aristimunha`_ and `Emily Schrag`_)
- Add 7 new imagined speech dataset adapters: :class:`moabb.datasets.AguileraRodriguez2025` (15 subjects, 4 Spanish words, traditional vs gamified paradigm), :class:`moabb.datasets.Nguyen2017_V`, :class:`moabb.datasets.Nguyen2017_S`, :class:`moabb.datasets.Nguyen2017_L`, and :class:`moabb.datasets.Nguyen2017_SL` (Nguyen et al. 2017 vowels / short words / long words / short-vs-long conditions), :class:`moabb.datasets.Nieto2022` (10 subjects, 4 directional tasks across inner / pronounced / visualized speech modalities, 128-ch BioSemi), and :class:`moabb.datasets.Pressel2016` (15 subjects, 11-class Spanish vowels and directional commands) (by `Bruno Aristimunha`_)
- Welcome **imagined speech** as a distinct category of imagery datasets with a dedicated documentation section (see :doc:`dataset_summary`), a new ``moabb/datasets/summary_imagined_speech.csv`` summary table, and a grouped ``Imagined Speech Datasets`` listing in the API reference. The new datasets continue to use the existing ``paradigm="imagery"`` tag so all motor-imagery paradigm classes work unchanged (by `Bruno Aristimunha`_)
- Add 2 new BCI Competition 2020 dataset adapters: :class:`moabb.datasets.BCIComp2020UpperLimb` (Track 4, 15 subjects, 3 grasping tasks on a single right arm, 3 recording days 7 days apart for session-to-session transfer evaluation) and :class:`moabb.datasets.BCIComp2020WalkingERP` (Track 5, 15 subjects, visual P300 oddball during walking at 1.6 m/s on a treadmill, simultaneous scalp-EEG + ear-EEG + EOG + IMU recording) (by `Bruno Aristimunha`_)
- Remove :class:`moabb.datasets.BCIComp2020IS` (BCI Competition 2020 Track 3 Imagined Speech): the released ``.mat`` files publish trials in a scrambled order without the original time information, so per-trial temporal context is lost and the dataset cannot be evaluated reliably — any reported accuracy on random splits is likely inflated by residual intra-block leakage. The authors could not be reached to recover the trial timing, so the loader is removed entirely (by `Bruno Aristimunha`_)
- Re-host :class:`moabb.datasets.Pressel2016` (from Google Drive) and :class:`moabb.datasets.Nguyen2017_V`/``_S``/``_L``/``_SL`` (from Dropbox) to Zenodo records ``10.5281/zenodo.19502780`` and ``10.5281/zenodo.19502794`` so automated download works without ``gdown``, Dropbox rate limits, or the 4 GB ZIP64 prefix bug in the upstream Nguyen archive. Metadata now points at the Zenodo DOI + repository (by `Bruno Aristimunha`_)
- Mark artifact trials in :class:`moabb.datasets.Pressel2016` with ``BAD_artifact`` annotations instead of silently dropping them at load time, so downstream ``reject_by_annotation`` pipelines decide how to handle them. ~52 percent artifact rate on subject 1, matching the 10-52 percent range reported in the paper (by `Bruno Aristimunha`_)
- Preserve :class:`moabb.datasets.BNCI2014_001` source artifact flags with optional ``artifact_handling`` annotation modes. ``SetRawAnnotations`` now keeps ``BAD_artifact``/``bnci_artifact`` (and any ``bad``-prefixed) annotations when it re-derives event annotations, so per-trial artifact flags survive the full ``get_data`` pipeline (this also makes the :class:`moabb.datasets.Pressel2016` ``BAD_artifact`` markers effective). ``reject_by_annotation`` is now exposed on all epoching paradigms (motor imagery, P300, SSVEP, c-VEP, resting state), letting users choose whether ``BAD_artifact`` trials are dropped during epoch generation (by `copilot-swe-agent`_ and `Bruno Aristimunha`_).
- Add unified interactive macro table for dataset summary page with 58 metadata columns, SearchPanes filtering, paradigm distribution bar, and CSV export (:gh:`1043` by `Bruno Aristimunha`_).
- Add rich HTML repr for preprocessing pipeline transformers: pipelines now render as interactive sklearn diagrams in Jupyter notebooks and sphinx-gallery docs, showing the three-stage flow (Raw, Epochs, Array) with readable step names, event lists, and key parameters instead of raw dict dumps (by `Zach Munro`_ and `Bruno Aristimunha`_).
- Expose ``motor_imagery`` and ``mental_arithmetic`` keyword-only parameters on :class:`moabb.datasets.Shin2017A` (default: MI=True, MA=False) and :class:`moabb.datasets.Shin2017B` (default: MI=False, MA=True), allowing users to load both conditions simultaneously while preserving backward compatibility (by `Bruno Aristimunha`_)
- Add resting state annotations and EMG channel support to :class:`moabb.datasets.Lee2019` resting state runs for BIDS export compatibility (by `Bruno Aristimunha`_)
- Skip zip extraction in :class:`moabb.datasets.GuttmannFlury2025` when files are already extracted, with ``/scratch`` fallback for NFS filesystems on compute nodes (by `Bruno Aristimunha`_)
- Re-enable auto-execution of the Riemannian Artifact Rejection tutorial (``examples/advanced_examples/plot_riemannian_artifact_rejection.py``) now that pyRiemann 0.11 is on PyPI with per-potato metrics and ``method_combination`` support on ``PotatoField`` (by `Bruno Aristimunha`_)
- Use NEMAR as the default download source for datasets with an assigned ``nemar_id``, while preserving existing dataset-specific downloaders as a fallback (by `Bruno Aristimunha`_).
- :meth:`moabb.datasets.base.BaseDataset.download` now fetches NEMAR's ``sourcedata/`` — the **original pre-BIDS distribution**, byte-identical to what the upstream host serves and stored under the same upstream filenames — instead of the deposit's BIDS copy. The BIDS copy is a re-encoding whose events and session/run labels differ from what each dataset's own loader produces, so substituting it would silently change results rather than only change where the bytes come from; ``sourcedata/`` changes the source without touching the science. Loading is unaffected: ``get_data`` still runs each dataset's own parser. Falls back to the dataset's upstream downloader when a deposit publishes no ``sourcedata/`` (by `Bruno Aristimunha`_).
- Serve the **original, pre-BIDS distribution** from NEMAR through the new :meth:`moabb.datasets.base.BaseDataset.sourcedata_path`. NEMAR deposits republish the files exactly as the authors distributed them under ``sourcedata/``, keeping the upstream filenames, so NEMAR can now stand in for upstream hosts that are slow, rate-limited, behind a bot gate, or retired. Passing ``subject=`` fetches a single subject, resolved through the deposit's ``sourcedata_provenance.json`` manifest (deposits enriched before that manifest recorded subjects fall back to the whole tree with a warning); without it the full ``sourcedata/`` is downloaded, because that tree keeps the upstream layout rather than a BIDS one. Backed by :func:`moabb.datasets.download.nemar_sourcedata_dl` (by `Bruno Aristimunha`_).
- Add :func:`moabb.set_download_provider` / :func:`moabb.get_download_provider` to pin where MOABB fetches data from: ``"auto"`` (default — NEMAR first, upstream fallback), ``"nemar"`` (NEMAR only; a failure is raised rather than silently falling back to a host the caller opted out of), or ``"upstream"`` (never use NEMAR). Also settable per run via the ``MOABB_DOWNLOAD_PROVIDER`` environment variable, which takes precedence over the stored config (by `Bruno Aristimunha`_).
- Add :class:`moabb.datasets.preprocessing.EuclideanAlignment`, a trial-level Euclidean Alignment transformer (He & Wu 2020; Junqueira et al. 2024) that whitens each trial by the inverse square root of the Euclidean mean covariance to remove per-domain covariance shift before a (deep) model sees the data. Inductive and leakage-free by default (``fit`` learns the reference from training trials, ``transform`` re-applies it to unseen trials); ``fit_transform`` gives the transductive, per-recording form. Accepts an :class:`mne.BaseEpochs` or an ``(n_trials, n_channels, n_times)`` ndarray, uses a shrinkage covariance estimator (``"lwf"``) for robustness, and adds no new dependency (``pyriemann >= 0.11`` is already required). Distinct from :class:`pyriemann.transfer.TLCenter`, which recenters covariance *matrices* (:gh:`1108` by `Bruno Aristimunha`_).
- Add an ``n_jobs`` parameter to :meth:`moabb.paradigms.base.BaseParadigm.get_data` and :meth:`moabb.datasets.base.BaseDataset.get_data` to load and preprocess subjects in parallel with :class:`joblib.Parallel`. Per-subject processing (reading, filtering, resampling, epoching) is independent, so this gives a near-linear speedup on datasets with many subjects, with identical numerical results. moabb's own patches to the shared BIDS cache files (``participants.tsv``/``.json``, ``dataset_description.json``) now take the mne-bids cross-process file lock, so parallel caching stays consistent (:gh:`1124` by `Bruno Aristimunha`_).
- Add ``examples/advanced_examples/plot_geometry_aware_recentering.py``, comparing a fitted training reference with a transductive, test-batch-updated tangent-space reference under within- and cross-session evaluation (by `Meysam Rahimipour`_).
- Drive cross-validation folds with any stock scikit-learn cross-validator passed as ``cv_class``, controlled by a ``groups`` argument — a metadata column name, a list of column names (compound key, e.g. ``["subject", "session"]``), or a callable ``metadata -> array`` — together with callable ``cv_kwargs`` resolved against the metadata (e.g. ``cv_class=PredefinedSplit`` with a ``test_fold`` callable to target a single fold). ``groups`` is exposed on :class:`moabb.evaluations.WithinSessionEvaluation`, :class:`moabb.evaluations.WithinSubjectEvaluation`, :class:`moabb.evaluations.CrossSessionEvaluation` and :class:`moabb.evaluations.CrossSubjectEvaluation` and threaded to their splitters; each splitter keeps its default grouping (``"subject"`` / ``"session"`` / labels) when ``groups`` is ``None``. :class:`moabb.evaluations.splitters.CrossDatasetSplitter` gains ``groups`` (its ``group_column`` argument is now a deprecated alias) (:gh:`1104` by `Bruno Aristimunha`_).
- Add :func:`moabb.analysis.meta_analysis.compute_lowest_subject_scores`, which selects one shared lowest-performing cohort per dataset from a mandatory, explicit reference pipeline and scores every pipeline on those exact subjects. The helper requires identical subject coverage across pipelines and macro-averages the supplied session scores per subject before ranking; it does not recompute subject-level F1 scores from predictions (:gh:`1133` by `Aditya Singh`_)

API changes
~~~~~~~~~~~
- None.

Requirements
~~~~~~~~~~~~
- Use :class:`pyriemann.clustering.PotatoField` per-potato metrics and the ``method_combination`` parameter (pyRiemann `PR #423 <https://github.com/pyRiemann/pyRiemann/pull/423>`_) used by the Riemannian Artifact Rejection tutorial (by `Bruno Aristimunha`_)
- Bump minimum supported Python to ``3.11`` (required by ``mne-bids >= 0.18``) (:gh:`1124` by `Bruno Aristimunha`_)
- Bump minimum ``mne-bids`` to ``0.19`` for its cross-process file lock (``mne_bids._fileio._open_lock``), used to keep parallel BIDS caching (``get_data(n_jobs>1)``) consistent. This also lets the BIDS cache drop the module-level monkey-patch of ``mne_bids.dig._write_dig_bids`` (mne-bids >= 0.19 writes the ``*_electrodes.json`` ``SpatialReference`` sidecar itself) and derive the ``Keywords`` field via ``make_dataset_description(keywords=...)`` instead of a post-write patch (:gh:`1124` by `Bruno Aristimunha`_)

Bugs
~~~~
- Restore the final ``AttributeError`` of the :mod:`moabb.pipelines` module-level ``__getattr__``, dropped in :gh:`692`. Unknown names evaluated to ``None`` instead of raising, so ``from moabb.pipelines import *`` failed with ``TypeError: 'NoneType' object is not iterable`` and a mistyped class name in a pipeline YAML surfaced as ``TypeError: 'NoneType' object is not callable`` (:gh:`1159` by `Iain`_)
- Fix :mod:`moabb.analysis.meta_analysis` rejecting non-finite score inputs instead of letting ``NaN`` or infinite values leak into low-level statistics. :func:`moabb.analysis.meta_analysis.compute_pvals_wilcoxon`, :func:`moabb.analysis.meta_analysis.compute_pvals_perm`, and :func:`moabb.analysis.meta_analysis.compute_effect` now require finite score tables; the all-zero Wilcoxon case still reports a one-tailed ``p=0.5`` in both directions and keeps off-diagonal p-values strictly inside ``(0, 1)`` for Stouffer's method; :func:`moabb.analysis.meta_analysis.compute_effect` reports ``0`` for identical zero-spread pairs and signed infinity for constant nonzero offsets; and :func:`moabb.analysis.meta_analysis.compute_pvals_corrected_ttest` now rejects non-finite score differences and non-finite ``n_train``/``n_test`` instead of collapsing a non-finite statistic to ``p=0.5`` (:gh:`678` by `Aditya Singh`_)
- Point :class:`moabb.datasets.Schrag2026Pediatric` at Zenodo version 3.0 and correct its licence. Versions 1.0 and 2 registered ``CC-BY-ND-4.0`` while the preprint stated CC-BY-4.0; the authors resolved that in version 3.0, whose Zenodo record registers ``CC-BY-4.0`` -- so the ``NoDerivatives`` term MOABB reported no longer applies. Version 3.0 also publishes one archive per subject, so loading a subject now downloads ~20-40 MB instead of the single ~1.2 GB archive that held all 47. (by `Bruno Aristimunha`_)
- Fix the ``LogVariance+LDA`` row of the benchmark results page (:doc:`paper_results`) linking to ``pipelines/LogVar_grid.yml``, which is the ``Log Variance SVM grid`` pipeline and classifies with ``SVC``. It now links to ``pipelines/LogVar.yml``, the ``Log Variance LDA`` pipeline the row reports. The ``LogVariance+SVM`` row keeps ``LogVar_grid.yml`` and loses its ``#L7`` fragment, which highlighted the shared ``LogVariance`` step rather than the ``SVC`` one (by `Bhargav Kowshik`_).
- Fix :class:`moabb.datasets.BNCI2022_001` epoching its instantaneous waypoint markers as 90-second trials: only ``trajectory_start`` is a trial event now (32 bounded, non-overlapping 90 s epochs per subject), and the loader annotates each trigger pulse once (rising edge) instead of once per held sample, which had inflated subject 1 to 33,114 annotations and a 364 GiB allocation. Waypoint and trajectory-end markers stay available as annotations on the loaded raws (:gh:`1143` by `Bruno Aristimunha`_)
- Retag :class:`moabb.datasets.Kaneshiro2015` from ``p300`` to ``imagery`` so its declared default paradigm accepts it: its six visual object categories carry no Target/NonTarget pair, so the P300 paradigm rejected every subject. The catalog row and documentation grouping move with it (:gh:`1143` by `Bruno Aristimunha`_)
- Allow :class:`moabb.paradigms.RestingStateToP300Adapter` to be constructed with defaults: ``events=None`` now means all of the dataset's events, matching how every in-repo usage builds it (:gh:`1143` by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Lee2024` silently dropping 345 upstream files. ``data_path`` no longer guesses filenames and skips failures: it downloads a real inventory -- the NEMAR deposit's provenance manifest when the sourcedata store is in use (so the NEMAR path never contacts the upstream host), or the upstream git tree otherwise -- through the shared :func:`moabb.datasets.download.data_dl`, which also serves the files from the NEMAR store. Subject 8's unpadded upstream names (``sub8_*``) are normalized to the padded names the loader reads, mixtures of combined and per-block training files and ``param.mat`` are covered by the inventory, and any download failure now raises instead of leaving a silently incomplete directory (:gh:`1142` by `Bruno Aristimunha`_)
- Read XDF recordings with a built-in minimal reader (``moabb.datasets._xdf``) instead of the optional ``pyxdf`` dependency, for all four XDF datasets: :class:`moabb.datasets.AguileraRodriguez2025`, :class:`moabb.datasets.Chen2017SingleFlicker`, :class:`moabb.datasets.Rozado2015` and :class:`moabb.datasets.Schrag2026Pediatric`. The immediate defect: AguileraRodriguez2025's recorder wrote a non-conforming XDF footer (float ``sample_count``), which makes ``pyxdf`` 1.17.5 raise ``ValueError`` for every gamified session; the built-in reader ignores footers entirely. It returns ``pyxdf``-shaped streams and applies the same per-segment linear dejittering to regular-rate streams, and applies ``pyxdf``'s clock-offset synchronization (Huber-ADMM robust fit, ported, BSD-2-Clause) before dejittering, in ``pyxdf``'s order. Validated against ``pyxdf`` on real recordings of each dataset: **bit-identical** loaded data for all four. The ``moabb[xdf]`` extra is kept as an empty no-op so existing install commands still work (by `Bruno Aristimunha`_)
- Prefetch the NEMAR sourcedata store inside :meth:`moabb.datasets.base.BaseDataset.get_data`: the store introduced in :gh:`1146` was only filled by an explicit :meth:`~moabb.datasets.base.BaseDataset.download` call, so a plain ``get_data()`` on a fresh machine still fetched from the upstream host even with the provider pinned to ``"nemar"``. The requested subjects' ``sourcedata/`` is now fetched before loading, with the provider policy ``download`` already implements: ``"upstream"`` skips NEMAR, ``"nemar"`` treats a failure as fatal, ``"auto"`` warns per subject and leaves that subject to the dataset's own downloader. Also fix the store fill in the deprecated :func:`moabb.datasets.download.data_path`: ``pooch.retrieve`` treats its destination as a *directory* holding ``<md5(url)>-<basename>``, and loaders such as :class:`moabb.datasets.Rodrigues2017`'s ``os.listdir()`` it, so a store hit written as a plain file at the destination raised ``NotADirectoryError``; the hit now lands inside the wrapper directory under pooch's unique name (by `Bruno Aristimunha`_)
- Wire the NEMAR sourcedata store into loading (:gh:`1147`): ``data_dl`` and the deprecated ``data_path`` now serve a requested file from the dataset's ``NEMAR/<nemar_id>/sourcedata/`` store before consulting the URL-derived layout, probing the store by the trailing segments of the URL path since it keeps the upstream filenames. ``dataset.download()`` followed by ``get_data()`` therefore no longer re-contacts the upstream host -- verified live against ``Schirrmeister2017``, whose host is currently unreachable. The URL-derived trees remain as lookups so nothing already downloaded is fetched again; ``force_update`` still refetches upstream and pinning the provider to ``"upstream"`` opts loading out of the store (:gh:`1146` by `Bruno Aristimunha`_)
- Store :class:`moabb.datasets.ErpCore2021` as the single combined BIDS dataset it is, with components separated by the ``task-`` entity in one shared ``MNE-erpcore2021-data`` root, instead of seven standalone per-component BIDS datasets; likewise store Dreyer2023 in one shared ``MNE-dreyer2023-data`` root, since the A/B/C classes only select subject ranges of one globally numbered dataset. Pre-existing downloads in the legacy separated layouts are still read without re-fetching (:gh:`1146` by `Bruno Aristimunha`_)
- Honor the download-flag contract across every dataset: ``CacheConfig.overwrite_*`` now erases the cache even when ``use=False`` (previously a silent no-op with the default config), :class:`moabb.datasets.CompoundDataset` forwards ``path``/``force_update``/``update_path``/``verbose`` to the wrapped dataset, ``data_path`` implementations that ignored ``path`` or ``force_update`` (14 datasets, including Kojima2024's narrowed signature that made ``download()`` raise ``TypeError``) now honor them, ``force_update`` also re-extracts stale archives, and a regression test enforces the contract for every future dataset. On the NEMAR side, :meth:`moabb.datasets.base.BaseDataset.download` falls back to the upstream host per failing subject instead of discarding the whole NEMAR batch, :meth:`~moabb.datasets.base.BaseDataset.sourcedata_path` matches provenance subjects by both the raw MOABB id and the dataset's ``nemar_subject_template`` label, transport failures are no longer misreported as "deposit publishes no sourcedata", and manifest filenames containing glob metacharacters are escaped before selection (:gh:`1146` by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Brandl2020` downloading HTML error pages instead of data. DepositOnce migrated to DSpace 7, whose web host now answers every path - including ones that were files - with HTTP 200 and a 1306-byte application shell, so all 16 subjects and the montage were cached as byte-identical HTML under their ``.mat`` names, with no error raised. Downloads now go to the DSpace REST host that serves the bytes, addressed by the per-file bitstream UUIDs that were already present in the module but unused, and each download is rejected and removed unless it really begins with the MATLAB file banner, so an error page can no longer be cached as data. :func:`moabb.datasets.download.data_dl` gains an optional ``fname`` for APIs whose download URLs do not end in the filename (:gh:`1141` by `Bruno Aristimunha`_)
- Fix dataset download paths that silently omitted files, returned nonexistent paths, or repeatedly extracted archives (:gh:`1135` by `Bruno Aristimunha`_).
- Use NEMAR's OpenNeuro rehosts for :class:`moabb.datasets.TrianaGuzman2024` and :class:`moabb.datasets.Chailloux2020` (:gh:`1136` by `Bruno Aristimunha`_).
- Fix :class:`moabb.datasets.Schirrmeister2017` re-downloading every recording. ``data_path`` moved each freshly fetched EDF out of the directory that :func:`moabb.datasets.download.data_dl` owns and into ``MNE-schirrmeister2017-data/<train|test>/``, so the next call found the download cache empty and fetched the whole file again. The refetched copy was then left behind because the destination already existed, leaving two copies of a multi-gigabyte recording on disk. ``data_path`` now returns the path :func:`~moabb.datasets.download.data_dl` reports and only reads from the old location when a file is already there, so an existing local copy is still reused and never re-downloaded (:gh:`851` by `Aditya Singh`_)
- Fix how the benchmark results page (:doc:`paper_results`) describes what its tables report. It stated that results are "mean accuracy and standard deviation across all folds for all sessions and subjects", and both halves are inaccurate: :class:`moabb.paradigms.MotorImagery` selects the metric from the number of classes, so two-class scenarios are scored with ROC-AUC rather than accuracy, and :class:`moabb.evaluations.WithinSessionEvaluation` averages the cross-validation folds within each session before returning a score, so the reported standard deviation is across (subject, session) pairs and not across individual folds (:gh:`1128` by `Bhargav Kowshik`_)
- Fix datasets ignoring a change of download directory: datasets now inherit ``MNE_DATA`` without persisting a redundant per-dataset mirror, and :func:`moabb.utils.set_download_dir` removes legacy ``MNE_DATASETS_<SIGN>_PATH`` entries that still mirror the previous shared location while preserving explicit overrides. :class:`moabb.datasets.RomaniBF2025ERP` now uses the same path mechanism and honours ``path`` and ``force_update``. Adds isolated regression coverage across every dataset (:gh:`1115` by `Bruno Aristimunha`_).
- Add a ``__repr__`` to :class:`moabb.datasets.base.BaseDataset` so datasets display by their code (e.g. ``BNCI2014-001``) when printed, instead of the verbose default ``<...object at 0x...>``. This declutters the output of ``print(paradigm.datasets)`` in the tutorials and of the paradigm and evaluation compatibility warnings (by `Danae`_)
- Add ``age_median`` field to :class:`moabb.datasets.metadata.schema.ParticipantMetadata` and populate ``age_std`` / ``age_median`` / ``n_blocks`` metadata for :class:`moabb.datasets.Rodrigues2017` (Alphawaves), fixing a ``TypeError`` at import time (by `Grace Xu`_)
- Fix :class:`moabb.datasets.BNCI2014_001` descriptive ``METADATA``, which had many fields copied from BCI Competition IV Data set 1. Correct ``n_subjects`` (4 → 9), ``n_classes`` (2 → 4), ``class_labels`` / ``events`` / ``imagery_tasks`` (now ``left_hand`` / ``right_hand`` / ``feet`` / ``tongue``), ``synchronicity`` (asynchronous → synchronous), ``sessions_per_subject`` (1 → 2), the per-session trial structure (288 trials, 6 runs of 48), the acquisition ``reference`` / ``ground`` / ``filters`` and the ``preprocessing`` band (0.5–100 Hz with a 50 Hz notch, no 100 Hz downsampling), and the dataset ``description`` so they all match the dataset's own constructor and docstring (:gh:`1094` by `YG-paaleee`_)
- Fix :class:`moabb.datasets.BNCI2014_001` stimulus protocol timing in the generated documentation figure to show 2 s fixation, 1.25 s cue, and motor imagery through t=6 s (by `Bruno Aristimunha`_)
- Fix stim-marker placement in :class:`moabb.datasets.BCIComp2020WalkingERP` (Track 5): ``build_raw_from_epochs`` was called with ``onset_sample=0``, which placed the event at sample 0 of each trial — the start of the pre-stim baseline (t=-190 ms), not the actual stimulus onset. With ``interval=[-0.19, 0.8]``, the paradigm was therefore reading the leading zero buffer as "pre-stim data" and missing the last 180 ms of real post-stim data. Now the loader passes ``onset_sample=19`` so the marker lands on t=0 and the interval picks the real 100-sample epoch as published (by `Bruno Aristimunha`_)
- Fix session key off-by-one in :class:`moabb.datasets.Lee2019` that caused silent data loss when filtering sessions, and improve session filtering in :class:`moabb.datasets.base.BaseDataset` to match compound session keys (e.g., ``"0train"``) by integer prefix (:gh:`1046` by `Benedetto Leto`_ and `Bruno Aristimunha`_).
- Fix BIDS conversion failures across multiple datasets: crop BDF/EDF signals to exact data records in ``bids_interface``, add standard montage fiducials when missing, fix :class:`moabb.datasets.BNCI2016_002` ``KeyError`` in event mapping, handle lowercase ``trigger`` attribute in :class:`moabb.datasets.BNCI2022_001` ``.mat`` files, detect and re-download truncated files in :class:`moabb.datasets.Kaneshiro2015`, add stim-channel annotations in :class:`moabb.datasets.Lee2024` for BIDS compatibility, convert µV to V in :class:`moabb.datasets.MartinezCagigal2023Checker` and :class:`moabb.datasets.MartinezCagigal2023Pary` to fix BDF physical range overflow, and handle alternate ``data`` key in :class:`moabb.datasets.Zuo2025` ``.mat`` files (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Chang2025` BIDS conversion crash by gracefully skipping subjects with missing directories or ``.set`` files (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.GuttmannFlury2025` BIDS export ``OSError`` by correcting channel types (``Trig`` → stim, ``HEO``/``VEO`` → eog, ``M1``/``M2`` → misc) so trigger channel values no longer exceed EEG physical range limits (by `Bruno Aristimunha`_)
- Fix ``numpy.void.get()`` error in :class:`moabb.datasets.Lee2019` resting state EMG channel handling (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.castillos2023.BaseCastillos2023` extraction check using wrong directory name (``4Class-VEP`` instead of ``4Class-CVEP``), causing re-extraction on every call, and replace fragile ``rstrip`` path derivation with proper ``os.path`` manipulation (by `Bruno Aristimunha`_)
- Fix data path lookup in :class:`moabb.datasets.Forenzo2023` that makes MOABB unable to find the downloaded data (:gh:`1048` by `Ethan Davis`_).
- Fix wrong paper reference in :class:`moabb.datasets.Thielen2021` (``associated_paper_doi`` pointed to the Ahmadi electrode-montage reference instead of the dataset's primary publication), restore Radboud data-repository DOI as ``__init__.doi``, and add regression test ``test_primary_paper_matches_dataset_code`` that validates every ``<Surname><Year>`` dataset against its cited primary paper (by `Bruno Aristimunha`_)
- Fix ``UnicodeEncodeError`` when the GBK codec fails on ``'\xef'`` in BIDS metadata export by explicitly setting ``encoding="utf-8"`` on file writes in ``bids_interface`` (:gh:`1059` by `sli930`_)
- Modified example usage and fixed epoch extraction with an adjustable buffer that prevents last epochs being dropped in :class:`moabb.datasets.RomaniBF2025ERP` (:gh:`1065` by `Michele Romani`_).
- Fix zip extraction in :class:`moabb.datasets.Wairagkar2018` dataset loader (:gh:`1066` by `Barış Talar`_).
- Fix EEG layout corruption in :class:`moabb.datasets.BNCI2020_002`: the F-contiguous ``bciexp.data`` was reshaped in default C-order, producing a trial-fastest interleaved layout that disagreed with the per-trial stim markers and made every epoch sample the wrong trial. The reshape now transposes to trial-major before flattening (by `Bruno Aristimunha`_).
- Fix ``stim_trial`` content in :class:`moabb.datasets.MartinezCagigal2023Checker` and :class:`moabb.datasets.MartinezCagigal2023Pary`: the channel was carrying the per-recording trial index instead of the attended command id, breaking multiclass classification across recordings. The marker is now the command id (resolved via the new :func:`moabb.datasets.utils.resolve_cvep_command_ids` helper), and the ``_trial_meta`` annotation extras gain a ``command_id`` key alongside ``trial_id`` (by `Bruno Aristimunha`_).
- Cache Figshare's file listing in :func:`moabb.datasets.download.fs_get_file_list` (process-level ``lru_cache``) and persist it on disk next to the data for MAMEM (:class:`moabb.datasets.MAMEM1`/``MAMEM2``/``MAMEM3``). Once a dataset has been downloaded, subsequent calls never contact Figshare; pass ``force_update=True`` to bypass both layers (by `Bruno Aristimunha`_).
- Fix Windows download path sanitization that changed absolute paths like ``C:\data`` into relative ``C-\data`` paths (:gh:`1079` by `Anton Andreev`_).
- Fix missing electrode positions (NaN xyz) in six motor-imagery datasets so topographic maps, interpolation, and spatial methods work: :class:`moabb.datasets.Forenzo2023` and :class:`moabb.datasets.GuttmannFlury2025_MI`/``_ME`` normalize Neuroscan ALL_CAPS labels and apply ``standard_1005`` (CB1/CB2 kept as ``misc``); :class:`moabb.datasets.Dreyer2023` falls back to ``standard_1005`` when the BIDS archive ships no ``electrodes.tsv``; :class:`moabb.datasets.BNCI2003_004` maps its 26 legacy Berlin channel labels to their modern 10-5 equivalents for exact positions; :class:`moabb.datasets.BNCI2014_002` applies an approximate 3x5 grid for its unlabeled small-Laplacian channels; and :class:`moabb.datasets.Zhang2017` applies the ``GSN-HydroCel-32`` montage in EGI sensor order. Adds the shared :func:`moabb.datasets.utils.set_neuroscan_montage` helper (:gh:`1089` by `Bruno Aristimunha`_).
- Fix ``BaseEvaluation._aggregate_fold_results`` aborting the whole evaluation with ``TypeError: agg function failed [how->mean,dtype->object]`` when a single fold contributes a non-numeric ``score`` (e.g. an error fold). The numeric aggregation columns are now coerced with ``pandas.to_numeric(errors="coerce")`` before ``groupby.agg``, so a bad fold becomes ``NaN`` and is skipped instead of taking down every subject/pipeline (:gh:`1095` by `Bruno Aristimunha`_).
- Fix :class:`moabb.evaluations.splitters.WithinSessionSplitter` and :class:`moabb.evaluations.splitters.WithinSubjectSplitter` overwriting an explicit ``n_splits`` passed through ``cv_kwargs`` with the ``n_folds`` default; the caller-provided ``n_splits`` now takes precedence, so a single holdout split can be requested directly via ``cv_class=StratifiedShuffleSplit, n_splits=1``. :class:`moabb.evaluations.WithinSessionEvaluation` and :class:`moabb.evaluations.WithinSubjectEvaluation` now honour the ``n_splits`` argument instead of always running 5 folds, and :class:`moabb.evaluations.splitters.WithinSubjectSplitter` now yields reproducible per-subject folds for a fixed ``random_state`` (:gh:`1106` by `Bruno Aristimunha`_).
- Evaluations now apply ``cv_kwargs`` to the default cross-validation class. Caller settings override splitter defaults, and splitter construction forwards each setting without duplicate keyword arguments (by `Stanley C.`_).
- Fix numeric sorting in the dataset summary tables (:doc:`dataset_summary`): columns containing the ``varies`` sentinel (e.g. ``Total_trials``) were auto-detected as strings by DataTables and sorted lexicographically (``11000 < 1114 < 11496``). A custom ``num-varies`` column type now treats such columns as numeric, sorting sentinel rows last while keeping their displayed text unchanged (:gh:`1118` by `Bhargav Kowshik`_).
- Fix ``make html`` crash in ``scripts/generate_macro_table.py`` when a dataset has a missing (``NaN``) value in an optional metadata column (country, DOI, data URL, ...): the float ``NaN`` is truthy, so it slipped past the ``if not value`` guards and crashed the string formatters (``TypeError: object of type 'float' has no len()``). ``_format_cell`` now normalizes ``NaN`` to ``None`` before dispatching, and ``_dataset_link``/``_paradigm_tag`` -- the only two format branches without an empty-value guard, which raised ``AttributeError`` on ``html.escape(None)`` -- guard it too, so all eleven branches render a missing cell as empty (:gh:`1117` by `Bhargav Kowshik`_).
- Fix ``extra_runs`` parameter behaviour in :class:`moabb.datasets.RomaniBF2025ERP`, and defaulted to `False` for fair cross-subject comparability.(by `Michele Romani`_).

Code health
~~~~~~~~~~~
- Point ``MANIFEST.in`` at the files the repository actually ships. Three of its six directives named ``README.rst``, ``LICENSE.txt`` and ``NOTICE.txt``; the repository has ``README.md`` and ``LICENSE``, and no notice file at all, so every ``python -m build --sdist`` printed three ``warning: no files found matching ...`` lines. The sdist contents are unchanged -- setuptools already picked up the readme and the license through ``project.readme`` and its default ``license-files`` -- only the warnings go away (by `Bhargav Kowshik`_).
- Bump the ``ruff-pre-commit`` hook from ``v0.15.9`` to ``v0.15.20`` (quarterly ``pre-commit.ci`` autoupdate). The bump is lint-neutral on the current tree: ``ruff check`` and ``ruff format --check`` return identical results at both pins across all 229 tracked ``*.py`` / ``*.pyi`` files, and ``pre-commit run --all-files`` rewrites no file (:gh:`1119` by `pre-commit-ci`_).
- Fix deprecated ``pyriemann.utils.{mean,covariance,base}`` import paths: bump the minimum ``pyriemann`` to ``0.12`` and update all import sites in ``moabb/pipelines/csp.py``, ``moabb/pipelines/classification.py``, ``moabb/datasets/preprocessing.py``, and the Riemannian artifact rejection example to use ``pyriemann.geometry.*`` (introduced in pyriemann 0.12, removal of the old paths scheduled for 0.14), and import ``Potato``/``PotatoField`` from ``pyriemann.artifact_detection`` (moved from ``pyriemann.clustering`` in 0.12) (by `copilot-swe-agent`_).
- Install CPU-only PyTorch wheels in CI by setting ``UV_TORCH_BACKEND=cpu`` in the test, braindecode, and docs workflows, so runners no longer download multi-GB CUDA builds of ``torch`` (pulled transitively via the ``deeplearning`` extra / braindecode) (:gh:`1083` by `Bhargav Kowshik`_).
- Fix :class:`moabb.evaluations.splitters.LearningCurveSplitter` not randomising its training subsample when ``groups`` are passed, which covers every learning curve run through :class:`moabb.evaluations.CrossSessionEvaluation` or :class:`moabb.evaluations.CrossSubjectEvaluation`. ``_get_data_size_subsets`` takes a prefix of the training indices, which is only a random draw because ``StratifiedShuffleSplit`` shuffles them; ``GroupShuffleSplit`` returns them ascending, so subsets could repeat across permutations and were biased toward the earliest samples in recording order. The grouped branch now lazily shuffles each consumed training fold before the prefix is taken; the ungrouped branch and held-out folds are unchanged for a given seed (:gh:`1158` by `Bhargav Kowshik`_).

Version 1.5.0  (Stable - PyPi)
-------------------------------

Enhancements
~~~~~~~~~~~~
- Add 9 new dataset adapters (8 SSVEP and 1 ERP) covering 357+ subjects: :class:`moabb.datasets.Liu2020BETA` (70 subjects, 40-class JFPM), :class:`moabb.datasets.Liu2022EldBETA` (100 elderly subjects, 9-class, BIDS/GDF format), :class:`moabb.datasets.Kim2025BetaRange` (40 subjects, 40-class beta-range), :class:`moabb.datasets.Dong2023` (59 subjects, 40-class), :class:`moabb.datasets.Lee2021Mobile_SSVEP` and :class:`moabb.datasets.Lee2021Mobile_ERP` (24 subjects, mobile BCI), :class:`moabb.datasets.Chen2017SingleFlicker` (12 subjects, spatial SSVEP), :class:`moabb.datasets.Wang2021Combined` (8 subjects, combined SSVEP), and :class:`moabb.datasets.Han2024Fatigue` (24 subjects, fatigue study with low/high frequency paradigms). Add shared utilities ``build_raw_from_epochs``, ``TSINGHUA_64CH_NAMES``, and ``FIGSHARE_DL_URL`` to ``moabb.datasets.utils`` (by `Bruno Aristimunha`_)
- Add 17 new motor imagery dataset adapters covering 345+ subjects: :class:`moabb.datasets.Tavakolan2017`, :class:`moabb.datasets.Zhang2017`, :class:`moabb.datasets.Forenzo2023`, :class:`moabb.datasets.Zhou2020`, :class:`moabb.datasets.Jeong2020`, :class:`moabb.datasets.Kaya2018`, :class:`moabb.datasets.Kumar2024`, :class:`moabb.datasets.Rozado2015`, :class:`moabb.datasets.Brandl2020`, :class:`moabb.datasets.Ma2020`, :class:`moabb.datasets.Wairagkar2018`, :class:`moabb.datasets.Wu2020`, :class:`moabb.datasets.Yang2025`, :class:`moabb.datasets.Chang2025`, :class:`moabb.datasets.HefmiIch2025`, :class:`moabb.datasets.TrianaGuzman2024`, :class:`moabb.datasets.Yi2025`, and :class:`moabb.datasets.Zuo2025` (by `Bruno Aristimunha`_)
- Add :class:`moabb.datasets.GuttmannFlury2025_MI`, :class:`moabb.datasets.GuttmannFlury2025_ME`, :class:`moabb.datasets.GuttmannFlury2025_SSVEP`, and :class:`moabb.datasets.GuttmannFlury2025_P300` multi-paradigm dataset adapters with Zenodo re-hosted data (by `Bruno Aristimunha`_)
- Add :class:`moabb.datasets.Liu2025` visual imagery dataset adapter (62 subjects) with Zenodo re-hosted data, and fix :class:`moabb.datasets.Zhou2020` download path (by `Bruno Aristimunha`_)
- Add :class:`moabb.datasets.Gao2026` visual imagery dataset adapter (25 subjects) (by `Bruno Aristimunha`_)
- Add 20 :class:`moabb.datasets.mainsah2025.Mainsah2025` (BigP3BCI) P300 dataset adapters (studies A-S2, ~305 subjects from PhysioNet) (by `Bruno Aristimunha`_)
- Add 3 new P300/ERP dataset adapters: :class:`moabb.datasets.Simoes2020` (15 ASD subjects, Zenodo re-hosted from Kaggle), :class:`moabb.datasets.Speier2017` (13 subjects, RSVP), :class:`moabb.datasets.Chailloux2020` (15 subjects) (by `Bruno Aristimunha`_)
- Add :meth:`~moabb.datasets.Stieger2021.get_trial_info` and :meth:`~moabb.datasets.Stieger2021.suggest_interval` methods to help users choose an optimal epoch interval for variable-length trials, and preserve per-trial ``triallength`` metadata through BIDS conversion via annotation extras (:gh:`816`)
- Redesign dataset API pages with a structured snapshot card, visual summary blocks, HED-tag visualization, benchmark highlights, citation/public API cards, and responsive mobile improvements (:gh:`1000` by `Bruno Aristimunha`_)
- Add GA4 pageview metrics and popularity ranking to dataset documentation cards, with inline sparkline charts showing 90-day traffic trends (by `Bruno Aristimunha`_)
- Refine dataset documentation cards by removing PapersWithCode links from summary tables, folding page-view metrics into the Citation & Impact card, and adding an expandable Overview teaser with a direct link to the Overview tab (:gh:`1025` by `Bruno Aristimunha`_)
- Polish API reference page with color-coded concept highlights, section breaks, table styling, and scoped CSS to avoid affecting other pages (by `Bruno Aristimunha`_)
- Implementation of Pseudo-Online framework (:gh:`641` by `Igor Carrara`_ and `Bruno Aristimunha`_)
- Introduce a new logo for the MOABB library (:gh:`858` by `Pierre Guetschel`_ and community)
- Better verbosity control for initialization of the library (:gh:`850` by `Bruno Aristimunha`_)
- Enhanced BNCI datasets with comprehensive participant demographics documentation (by `Bruno Aristimunha`_)
- Added ``_participant_demographics`` class attribute to BNCI2014-002, BNCI2014-009, BNCI2015-001, and BNCI2015-004 for programmatic access to demographics (by `Bruno Aristimunha`_)
- Improved BIDS conversion with guaranteed montage preservation for all BNCI datasets (by `Bruno Aristimunha`_)
- Dataset-specific metadata extraction for BNCI2014-001, BNCI2014-004, and BNCI2014-008 with age, gender, and clinical information (by `Bruno Aristimunha`_)
- Improved error messages for dataset compatibility checks in evaluations - now provides specific reasons when datasets are incompatible (e.g., "dataset has only 1 session(s), but CrossSessionEvaluation requires at least 2 sessions") by `Bruno Aristimunha`_
- Ability to join rows from the tables of MOABB predictive performance scores and detailed CodeCarbon compute profiling metrics by the column `codecarbon_task_name` in MOABB results and the column `task_name` in CodeCarbon results (:gh:`866` by `Ethan Davis`_).
- Adding two c-VEP datasets: :class:`moabb.datasets.MartinezCagigal2023Checker` and :class:`moabb.datasets.MartinezCagigal2023Pary` by `Victor Martinez-Cagigal`_
- Allow custom paradigms to have multiple scores for evaluations (:gh:`948` by `Ethan Davis`_)
- Ability to parameterize the scoring rule of paradigms (:gh:`948` by `Ethan Davis`_)
- Extend scoring configuration to accept lists of metric callables, scorer objects, and tuple kwargs (e.g., `needs_proba`/`needs_threshold`) for multi-metric evaluations (:gh:`948` by `Ethan Davis`_ and `Bruno Aristimunha`_)
- Implement :class:`moabb.evaluations.WithinSubjectSplitter` for k-fold cross-validation within each subject across all sessions (by `Bruno Aristimunha`_)
- Add ``cv_class`` and ``cv_kwargs`` parameters to all evaluation classes (WithinSessionEvaluation, CrossSessionEvaluation, CrossSubjectEvaluation) for custom cross-validation strategies (:gh:`963` by `Bruno Aristimunha`_)
- Implement ``LearningCurveSplitter`` as a dedicated sklearn-compatible cross-validator for learning curves, enabling learning curve analysis with any evaluation type (:gh:`963` by `Bruno Aristimunha`_)
- Flattened parallel evaluation: CV folds are now evaluated in parallel within each dataset via ``_process_parallel()``, replacing per-fold sequential evaluation while preserving per-dataset scheduling (by `Bruno Aristimunha`_)
- Auto-generate dataset documentation admonitions (Participants, Equipment, Preprocessing, Data Access, Experimental Protocol) from class-level ``METADATA`` when missing, while preserving manually written sections (:gh:`960` by `Bruno Aristimunha`_)
- Add a "Report an Issue on GitHub" feedback section to all dataset docstrings so users can easily report dataset problems (:gh:`982` by `Bruno Aristimunha`_)
- Add ``additional_metadata`` parameter to ``paradigm.get_data()`` to fetch additional metadata columns from BIDS ``events.tsv`` files. Supports ``"all"`` to load all columns or a list of specific column names (:gh:`744` by `Matthias Dold`_)
- Add ``get_additional_metadata()`` method to :class:`moabb.datasets.base.BaseDataset` allowing datasets to provide additional metadata for epochs. Implemented for BIDS datasets in :class:`moabb.datasets.base.BaseBIDSDataset` (:gh:`744` by `Matthias Dold`_)
- Add automatic HED 8.4.0 (Hierarchical Event Descriptors) annotations to BIDS export with 83 validated paradigm-specific tags covering all MOABB datasets, ``HEDVersion`` in ``dataset_description.json``, events.json sidecar patching, per-dataset override via ``ExperimentMetadata.hed_tags``, and ``Label/`` fallback for unmapped events (:gh:`974` by `Bruno Aristimunha`_)
- Add tutorial on time-resolved decoding with :class:`mne.decoding.SlidingEstimator`, showing how to evaluate per-time-point AUC across subjects as an alternative to pseudo-online evaluation (:gh:`718` by `Bruno Aristimunha`_)
- Add advanced tutorial on Riemannian Artifact Rejection (Riemannian Potato and Potato Field) as a pre-processing step using pipeline surgery (by `Davoud Hajhassani`_ and `Bruno Aristimunha`_)
- Simplify the Riemannian Artifact Rejection tutorial by using pyRiemann's enhanced ``PotatoField`` API (per-potato metrics and configurable p-value combination), and refresh the 2D potato visualization to better match the pyRiemann reference (:gh:`1011` by `Bruno Aristimunha`_)
- Add pipeline surgery methods (``find_steps``, ``insert_step``, ``remove_step``) to ``FixedPipeline`` for easier pipeline manipulation (by `Davoud Hajhassani`_ and `Bruno Aristimunha`_)
- Add license metadata to all datasets with known licenses, covering BNCI, BrainInvaders, ErpCore2021, Castillos, MartinezCagigal2023, Beetl2021, Kojima2024, Dreyer2023, and many others (:gh:`989` by `Bruno Aristimunha`_)
- Add parametrized test ``test_all_datasets_have_license`` to ensure all datasets declare a license in their documentation metadata (:gh:`989` by `Bruno Aristimunha`_)
- Add and correct ``license`` and ``repository`` fields in ``DocumentationMetadata`` across all datasets against upstream sources; standardize all license strings to SPDX identifiers; correct DOIs for BNCI2014_002 and MAMEM1/2/3 datasets (by `Katelyn Begany`_)
- Validate and correct metadata across 45 datasets against original publications, fixing ~920 fields including country codes, preprocessing conflation, reference electrodes, and fabricated auxiliary channels (:gh:`1001` by `Bruno Aristimunha`_)
- Add :meth:`~moabb.datasets.base.BaseDataset.convert_to_bids` method for exporting raw EEG datasets to clean BIDS-compliant directory structures without processing-pipeline hash in filenames (by `Bruno Aristimunha`_)
- Expose ``subjects`` and ``sessions`` parameters on all dataset constructors to allow filtering at instantiation time (e.g., ``PhysionetMI(subjects=[1, 2, 3])``). Add ``all_subjects`` property and ``sessions`` parameter to ``get_data()`` (by `Bruno Aristimunha`_)
- Enhance Tutorial 4 ("Creating a dataset class") with a new section demonstrating :class:`~moabb.datasets.base.BaseBIDSDataset` and :class:`~moabb.datasets.base.LocalBIDSDataset` as the recommended approach for adding BIDS-format datasets to MOABB (:gh:`1007` by `Bruno Aristimunha`_)
- Add Copy and CSV export buttons to benchmark results tables on the results webpage, enabling users to copy or download table data directly (:gh:`1002` by `Bruno Aristimunha`_)
- Add license chip with official Creative Commons SVG icons to dataset documentation pages, showing license type with inline icons and links to license deeds (:gh:`1015` by `Bruno Aristimunha`_)
- Add adjusted chance levels, distribution plot, and restyle analysis plots with colorblind-friendly palette (:gh:`1019` by `Bruno Aristimunha`_)
- Enrich documentation metadata for Hinss2021, ErpCore2021 (all 7 variants), Schirrmeister2017, MartinezCagigal2023 (Checker + Pary), and Rodrigues2017 with investigators, institution, country, ethics approval, funding, contact info, acknowledgements, and citation instructions extracted from published papers. All 83 datasets now have ``investigators`` populated (:gh:`1017` by `Bruno Aristimunha`_)
- Add ``return_all_modalities`` keyword-only parameter to :class:`moabb.datasets.base.BaseDataset` and 30+ multi-modal dataset subclasses, allowing users to retain non-EEG channels (EOG, EMG, ECG, misc) when loading data. Accepts ``True`` (all non-stim channels), or a ``dict`` of :func:`mne.pick_types` keyword arguments for fine-grained control (e.g. ``dict(eeg=True, eog=True)``). The setting is respected through the preprocessing pipeline (``RawToEpochs``) and BIDS conversion so non-EEG channels survive epoching and export. Add shared ``pick_channels_for_modalities()`` helper to ``moabb.datasets.utils`` (:gh:`966`, :gh:`1030` by `Bruno Aristimunha`_)
- Add new ``moabb.analysis.neural_signatures`` module with interactive Plotly-based neural signature visualizations for all five BCI paradigms: Motor Imagery ERD/ERS topomaps, P300/ERP waveforms, SSVEP power spectra and SNR, c-VEP evoked responses with PSD, and Resting State band power distributions. Public API: ``generate_neural_signature``, ``neural_signature_html``, ``get_plotly_template``, ``get_plotly_colorscale``. Produces standalone HTML reports with MOABB branding, interactive SVG head diagrams, electrode selection, and per-subject views (:gh:`1039` by `Bruno Aristimunha`_)
- Add ``generate_figures`` parameter to :meth:`~moabb.datasets.base.BaseDataset.convert_to_bids` for optional neural signature generation into ``{bids_root}/derivatives/neural_signatures/`` during BIDS export (:gh:`1039` by `Bruno Aristimunha`_)
- Conditionally export ``generate_neural_signature`` and ``neural_signature_html`` from ``moabb.analysis`` when ``plotly`` is installed (:gh:`1039` by `Bruno Aristimunha`_)

API changes
~~~~~~~~~~~
- Removed ``SinglePass`` and ``FilterBank`` intermediate classes from motor imagery and P300 paradigms. ``FilterBankLeftRightImagery`` now inherits from ``LeftRightImagery``, ``FilterBankMotorImagery`` inherits from ``MotorImagery``, and ``P300`` inherits directly from ``BaseP300``. ``RestingStateToP300Adapter`` now inherits from ``BaseP300``. Docstring inheritance is handled via ``NumpyDocstringInheritanceInitMeta`` (:gh:`467` by `Bruno Aristimunha`_).
- Allow CodeCarbon script level configurations when instantiating a :class:`moabb.evaluations.base.BaseEvaluation` child class (:gh:`866` by `Ethan Davis`_).
- When CodeCarbon is installed, MOABB HDF5 results have an additional column `codecarbon_task_name`. If CodeCarbon is configured to save to file, its own tabular results have a column `task_name`. These columns are unique UUID4s. Related rows can be joined to see detailed costs and benefits of predictive performance and computing profiling metrics (:gh:`866` by `Ethan Davis`_).
- Isolated model fitting, duration tracking, and CodeCarbon compute profiling tracking. New and consistent ordering of duration and CodeCarbon tracking across all evaluations: (Higher priority, closest to model fitting) required duration tracking, (lower priority, second closest to model fitting) optional CodeCarbon tracking (:gh:`866` by `Ethan Davis`_).
- Replaced unreliable wall clock duration tracking (Python's `time.time()`) in favor of performance counter duration tracking (Python's `time.perf_counter()`) (:gh:`866` by `Ethan Davis`_).
- Enable choice of online or offline CodeCarbon through the parameterization of `codecarbon_config` when instantiating a :class:`moabb.evaluations.base.BaseEvaluation` child class (:gh:`956` by `Ethan Davis`_)
- Renamed stimulus channel from ``stim`` to ``STI`` in BNCI motor imagery and error-related potential datasets for clarity and BIDS compliance (by `Bruno Aristimunha`_).
- Added four new BNCI P300/ERP dataset classes: :class:`moabb.datasets.BNCI2015_009` (AMUSE), :class:`moabb.datasets.BNCI2015_010` (RSVP), :class:`moabb.datasets.BNCI2015_012` (PASS2D), and :class:`moabb.datasets.BNCI2015_013` (ErrP) (by `Bruno Aristimunha`_).
- Removed ``data_size`` and ``n_perms`` parameters from :class:`moabb.evaluations.WithinSessionEvaluation`. Use ``cv_class=LearningCurveSplitter`` with ``cv_kwargs=dict(data_size=..., n_perms=...)`` instead (:gh:`963` by `Bruno Aristimunha`_)
- Learning curve results now automatically include "data_size" and "permutation" columns when using ``LearningCurveSplitter`` (:gh:`963` by `Bruno Aristimunha`_)
- Replace wildcard imports with explicit class imports in ``moabb.paradigms`` (:gh:`1004` by `Bruno Aristimunha`_)

Requirements
~~~~~~~~~~~~
- Allows CodeCarbon environment variables or a configuration file to be defined in the home directory or the current working directory (:gh:`866` by `Ethan Davis`_).
- Added ``filelock`` as a core dependency to fix missing import errors in utils (:gh:`959` by `Mateusz Naklicki`_).
- Switch ``pyriemann`` dependency from GitHub source back to PyPI (``>=0.7``). The Riemannian Artifact Rejection tutorial still requires ``pyriemann`` from source for ``PotatoField`` features and is no longer auto-executed during doc builds (:gh:`1011` by `Bruno Aristimunha`_)
- Add type hints to :class:`moabb.evaluations.base.BaseEvaluation` and all concrete evaluation classes (:gh:`732` by `Sarthak Tayal`_)
- Add ``plotly>=5.18.0`` as optional ``interactive`` dependency (``pip install moabb[interactive]``), included in ``moabb[all]`` (:gh:`1039` by `Bruno Aristimunha`_)

Bugs
~~~~
- Fix trial acceptance condition in :class:`moabb.datasets.Stieger2021` that allowed epochs
  to extend beyond actual motor imagery duration into adjacent trials' resting periods (:gh:`816`)
- Fix DOI escaping in "See DOI" fallback link on dataset citation cards (:gh:`1000` by `Bruno Aristimunha`_)
- Prefer paper DOI over data DOI in dataset citation card when both are available (:gh:`1000` by `Bruno Aristimunha`_)
- Fix timeline SVG card artifact caused by link styling on dataset pages (by `Bruno Aristimunha`_)
- Fix dataset documentation teaser rendering by skipping raw reStructuredText directives in previews, hiding empty page-view rows when analytics are unavailable, and clearing dataset summary reST warnings (:gh:`1025` by `Bruno Aristimunha`_)
- Fix class-balance visualization counts by normalizing metadata/event class labels (e.g., ``NonTarget`` vs ``non-target``) and use the first valid dataset subject in generated quickstart snippets instead of hardcoded ``subjects=[1]`` (:gh:`1000` by `Bruno Aristimunha`_)
- Fix missing ``P300`` from the list of valid paradigms in the :func:`moabb.benchmark` docstring (by `Bruno Aristimunha`_)
- Fix critical trigger alignment bug in :class:`moabb.datasets.Liu2024` where ``create_event_array()`` selected the first 40 of 120 STI triggers (mixing instruction, MI, and break onsets) instead of filtering for only the MI onset triggers (value=2). Also fix swapped left/right hand label mapping in ``encoding()`` and correct epoch interval from ``(2, 6)`` to ``(0, 4)`` to match MI onset triggers (by `Bruno Aristimunha`_)
- Fixed incorrect DOIs in Dreyer2023, RomaniBF2025ERP, BNCI2015_003, BNCI2015_004, and BNCI2015_012 datasets (:gh:`977` by `Bruno Aristimunha`_)
- Added missing metadata DOIs for AlexMI, PhysionetMI, GrosseWentrup2009, Shin2017A, Shin2017B, BNCI2014_004, and BNCI2003_004 datasets (:gh:`977` by `Bruno Aristimunha`_)
- Fixed montage not being set before BIDS cache conversion in BNCI datasets (by `Bruno Aristimunha`_)
- Fixed measurement date setting for BNCI datasets to use specific collection years from papers (by `Bruno Aristimunha`_)
- Ensured proper subject ID assignment for BIDS compliance across all BNCI datasets (by `Bruno Aristimunha`_)
- Correct :class:`moabb.pipelines.classification.SSVEP_CCA`, :class:`moabb.pipelines.classification.SSVEP_TRCA` and :class:`moabb.pipelines.classification.SSVEP_MsetCCA` behavior (:gh:`625` by `Sylvain Chevallier`_)
- Fix scikit-learn LogisticRegression elasticnet penalty parameter deprecation by re-adding `penalty='elasticnet'` for ElasticNet configurations with `0 < l1_ratio < 1` (:gh:`869` by `Bruno Aristimunha`_)
- Fixing option to pickle model (:gh:`870` by `Ethan Davis`_)
- Normalize Zenodo download paths and add a custom user-agent to improve download robustness (:gh:`946` by `Bruno Aristimunha`_)
- Use the BNCI mirror host to avoid download timeouts (:gh:`946` by `Bruno Aristimunha`_)
- Repair incomplete or corrupted :class:`moabb.datasets.Zhou2016` subject downloads by validating extracted EEG/events files and re-downloading under a subject-level lock, preventing empty-session failures during parallel docs/CI runs (by `Bruno Aristimunha`_)
- Prevent Python mutable default argument when defining CodeCarbon configurations (:gh:`956` by `Ethan Davis`_)
- Fix copytree FileExistsError in BrainInvaders2013a download by adding dirs_exist_ok=True (by `Bruno Aristimunha`_)
- Ensure optional additional scoring columns in evaluation results (:gh:`957` by `Ethan Davis`_)
- Fix pandas ``ArrowStringArray`` shuffle warning by converting ``.unique()`` results to numpy arrays in splitters, avoiding issues with newer pandas versions (:gh:`963` by `Bruno Aristimunha`_)
- Fix crash in :class:`moabb.datasets.Huebner2017` when regex match on vhdr filenames returns ``None`` (:gh:`1036` by `Sarthak Tayal`_)
- Replace production ``assert`` statements with proper ``ValueError`` / ``TypeError`` exceptions across analysis, pipelines, paradigms, and datasets modules (:gh:`1036` by `Sarthak Tayal`_)
- Fix silent pipeline name collision in ``moabb.pipelines.utils.create_pipeline_from_config`` by raising ``ValueError`` on duplicate names (:gh:`1036` by `Sarthak Tayal`_)
- Replace bare ``print()`` calls with proper logging in :class:`moabb.datasets.MartinezCagigal2023Checker` (:gh:`1036` by `Sarthak Tayal`_)
- ``LearningCurveSplitter`` now skips training splits that collapse to a single class (e.g., with very small ``data_size``) and emits a ``RuntimeWarning`` instead of producing NaN results (:gh:`963` by `Bruno Aristimunha`_)
- Fix double µV-to-V conversion in BNCI2003-004 and BNCI2015-006: data loaded in microvolts was labeled as volts without unit conversion, causing a second scaling during EDF export via ``mne_bids`` (by `Bruno Aristimunha`_)
- Fix ``Beetl2021_A`` and ``Beetl2021_B`` 403 Forbidden errors by skipping Figshare API calls when data already exists locally, and fix double-nested zip extraction directory structure (:gh:`969` by `Bruno Aristimunha`_)
- Fix wrong channel names in Riemannian Artifact Rejection tutorial that caused ``pick()`` to fail on BNCI2014-009 (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.RomaniBF2025ERP` to follow MOABB nomenclature pattern by using dynamic folder name ``MNE-{code}-data`` instead of hardcoded folder name. Automatically migrates legacy folder ``BrainForm-BIDS-eeg-dataset`` to new nomenclature for backward compatibility (by `Bruno Aristimunha`_)
- Move BIDS cache lock file from the BIDS subject folder to the ``code/`` folder for BIDS validator compliance. Lock files are now written per-session as ``code/sub-{subject}_ses-{session}_desc-{hash}_lockfile.json``. Backward compatibility is preserved for caches created with the old location (:gh:`986` by `Pierre Guetschel`_ and `Bruno Aristimunha`_)
- Fixed ``erase()`` in ``BIDSInterfaceBase`` to handle multi-session datasets correctly by using per-session ``rm()`` calls instead of a single subject-level call, which previously caused a ``RuntimeError`` when looking up ``scans.tsv`` across multiple sessions (:gh:`986` by `Pierre Guetschel`_ and `Bruno Aristimunha`_)
- Fix ``MOABB_RESULTS`` default path to respect ``MNE_DATA`` configuration instead of hardcoding ``~/mne_data``, and fix docs CI cache to use workspace-relative ``MNE_DATA`` path and cache ``~/.mne`` config directory (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.RomaniBF2025ERP` ``get_data()`` failing with description merge error when adding stim channel, causing sessions to be silently dropped (:gh:`991` by `Bruno Aristimunha`_)
- Fix docs CI cache: set ``MNE_DATA`` env var and persist ``~/.mne`` config directory so dataset paths survive cache restore (by `Bruno Aristimunha`_)
- Fix CI dataset cache reuse across commits/PR updates by using stable cache keys and default-branch cache saves for docs/tests workflows, avoiding repeated dataset downloads (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Liu2024` download failure by switching Figshare URLs from ``figshare.com/ndownloader`` to ``ndownloader.figshare.com`` and adding ``BadZipFile`` recovery for corrupted cached downloads (:gh:`992` by `Bruno Aristimunha`_)
- Remove redundant ``autoattribute METADATA`` from MartinezCagigal2023 Checker and Pary docstrings (:gh:`1022` by `Bruno Aristimunha`_)
- Fix TRCA Riemannian mean convergence failure by regularizing ill-conditioned cross-covariance matrices in :class:`moabb.pipelines.classification.SSVEP_TRCA`. Eigenvalue clamping bounds the condition number, eliminating ``Convergence not reached`` and ``invalid value encountered in log`` warnings (by `Bruno Aristimunha`_)
- Fix SSVEP CCA-family estimator consistency and eCCA formulation:
  :class:`moabb.pipelines.classification.SSVEP_CCA`,
  :class:`moabb.pipelines.classification.SSVEP_MsetCCA`,
  :class:`moabb.pipelines.classification.SSVEP_itCCA`, and
  :class:`moabb.pipelines.classification.SSVEP_eCCA` now return predictions in the same label space as ``classes_`` and align ``predict_proba`` columns with ``classes_`` order. :class:`moabb.pipelines.classification.SSVEP_CCA` and :class:`moabb.pipelines.classification.SSVEP_eCCA` now infer frequencies robustly from epochs metadata (with ``freq_map`` override), and :class:`moabb.pipelines.classification.SSVEP_eCCA` now uses the corrected 4-feature filter assignments with updated reference/citation alignment (by `Bruno Aristimunha`_)
- Add documentation note to :class:`moabb.datasets.PhysionetMI` that subject 88 was recorded at 128 Hz instead of 160 Hz, which causes errors when loaded alongside other subjects (:gh:`538` by `Bruno Aristimunha`_)
- Fix BIDS validator compliance: monkey-patch ``mne_bids`` to generate ``electrodes.json`` sidecar with ``SpatialReference`` key required by BIDS validator v2.4.0 when ``space-CapTrak`` entity is present (by `Bruno Aristimunha`_)
- Fix ``HardwareFilters`` BIDS sidecar format: wrap flat filter dicts in the required nested structure ``{"FilterName": {"key": "value"}}`` instead of writing a flat dict, and wrap string filters similarly (by `Bruno Aristimunha`_)
- Fix ``doi`` field in ``dataset_description.json`` to use BIDS-required ``doi:<value>`` format by adding the ``doi:`` prefix when missing (by `Bruno Aristimunha`_)
- Fix ``write_raw_bids`` overwrite error for multi-session datasets by detecting when a subject already exists in ``participants.tsv`` and setting ``overwrite=True`` for subsequent sessions (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Ofner2017` generic channel names (``eeg-0`` .. ``eeg-60``) in subject 1 execution GDF files by mapping them to correct 10-20 montage labels (by `Bruno Aristimunha`_)
- Fix :class:`moabb.datasets.Wang2021Combined` segfault during BIDS conversion by switching from ``mne.io.read_raw_ant`` to ``mne.io.read_raw_cnt``, avoiding a crash in the ANT reader's C library (libEep) on macOS (by `Bruno Aristimunha`_)
- Fix brittle channel picking in ``BIDSInterfaceRawEDF`` that enumerated every MNE channel type keyword; replaced with stim-exclusion approach (:gh:`1030` by `Bruno Aristimunha`_)
- Fix ``set_montage`` crash in :class:`moabb.datasets.Thielen2015` when ``return_all_modalities=True`` by retyping ANA/EXG channels to ``misc`` (:gh:`1030` by `Bruno Aristimunha`_)
- Fix duplicate stim channels and dead CPz reference channel in :class:`moabb.datasets.Liu2024` when ``return_all_modalities=True`` (:gh:`1030` by `Bruno Aristimunha`_)
- Fix ``RawToEpochs`` silently stripping all non-EEG channels regardless of ``return_all_modalities`` setting (:gh:`1030` by `Bruno Aristimunha`_)
- Fix HED annotation semantics for Motor Imagery events per expert review: decompose each MI event into separate ``(Sensory-event, Experimental-stimulus, Visual-presentation)`` and ``(Agent-action, ...)`` top-level groups per HED Rules 2b/2e/2f, remove conflated ``Cue`` + ``Experimental-stimulus`` roles, fix SSVEP ``rest`` tag to ``Experiment-structure``, and extract shared ``_MI_SENSORY`` constant to reduce tag duplication. Revert arrow-specific cues from paradigm-level HED defaults to generic sensory prefix, and add per-dataset ``hed_tags`` overrides for the 6 datasets that actually use arrow cues (BNCI2014-001, BNCI2014-004, Lee2019_MI, Zhou2016, Shin2017A, GrosseWentrup2009) (:gh:`1035` by `Bruno Aristimunha`_)

Code health
~~~~~~~~~~~
- Generate dataset timeline SVGs at Sphinx build time instead of tracking pre-rendered files in git (by `Bruno Aristimunha`_)
- Fix Sphinx documentation warnings and move sliding-estimator tutorial to advanced examples (by `Bruno Aristimunha`_)
- Fix autosummary descriptions in API page by skipping ``dataset_timeline_ext`` in summary context (by `Bruno Aristimunha`_)
- Hide right sidebar and admonition icons on dataset pages for a cleaner layout using per-page meta directives (by `Bruno Aristimunha`_)
- Add GA4 pageview export script and CI workflow integration for automated dataset traffic metrics (by `Bruno Aristimunha`_)
- Resolve all 216 pytest warnings across the test suite by addressing root causes: clear Epochs annotations before concatenation, replace lambda with named function in test pipelines, re-apply montage after ``add_reference_channels``, conditionally pass ``groups`` parameter in splitters using ``GroupsConsumerMixin``, use ``os.environ`` in ``FakeDataset`` to avoid non-standard config warnings, and suppress intentional ``OptunaSearchCV`` experimental warnings at init (by `Bruno Aristimunha`_)
- Added systematic DOI validation test suite that checks format, docstring tracking, resolution, and author overlap across all datasets (:gh:`977` by `Bruno Aristimunha`_)
- Further reorganized BNCI datasets into year-specific modules (``bnci_2003``, ``bnci_2014``, ``bnci_2015``, ``bnci_2019``) with shared helpers in ``legacy_base`` for clearer maintenance. The temporary ``legacy.py`` file has been removed (by `Bruno Aristimunha`_).
- Added new datasets :class:`moabb.datasets.BNCI2020_001`, :class:`moabb.datasets.BNCI2020_002`, :class:`moabb.datasets.BNCI2022_001`, :class:`moabb.datasets.BNCI2025_001`, and :class:`moabb.datasets.BNCI2025_002` (by `Bruno Aristimunha`_).
- Persist docs/test CI MNE dataset cache across runs to reduce cold-cache downloads (:gh:`946` by `Bruno Aristimunha`_)
- Refactor evaluation scoring into shared utility functions for future improvements (:gh:`948` by `Bruno Aristimunha`_)
- Centralize CV resolution in BaseEvaluation with new ``_resolve_cv()`` method for consistent cross-validation handling across all evaluation types. Add ``_build_result()`` and ``_build_scored_result()`` helpers to centralize result dict construction across WithinSession, CrossSession, and CrossSubject evaluations, replacing manual dict assembly in each (:gh:`963` by `Bruno Aristimunha`_)
- Remove redundant learning curve methods (``get_data_size_subsets()``, ``score_explicit()``, ``_evaluate_learning_curve()``) from WithinSessionEvaluation in favor of unified splitter-based approach (:gh:`963` by `Bruno Aristimunha`_)
- Generic metadata column registration: ``LearningCurveSplitter`` declares a ``metadata_columns`` class attribute, and ``BaseEvaluation`` auto-detects it via ``hasattr(cv_class, "metadata_columns")`` instead of hardcoding class checks, making it extensible to future custom splitters (:gh:`963` by `Bruno Aristimunha`_)
- Fix ``get_n_splits()`` delegation in ``WithinSessionSplitter`` and ``WithinSubjectSplitter`` to properly forward to the inner ``cv_class.get_n_splits()`` instead of hardcoding ``n_folds``, giving correct split counts when using custom CV classes like ``LearningCurveSplitter`` (:gh:`963` by `Bruno Aristimunha`_)
- Remove dead ``_fit_and_score()`` function and unused ``paradigm``/``mne_labels`` parameters from ``_evaluate_fold()`` in ``evaluations/base.py`` (by `Bruno Aristimunha`_)
- Memory optimization in ``_process_parallel()``: pass ``X``, ``y``, ``metadata`` as top-level positional args to ``joblib.delayed()`` so the loky backend can auto-mmap large numpy arrays, avoiding N full copies for N parallel tasks (by `Bruno Aristimunha`_)
- Remove duplicate ``get_inner_splitter_metadata()`` from ``WithinSessionSplitter``, ``WithinSubjectSplitter``, and ``CrossSubjectSplitter``. All splitters now store a ``_current_splitter`` reference, and ``BaseEvaluation._build_scored_result()`` reads metadata generically from it (:gh:`963` by `Bruno Aristimunha`_)
- Extract ``_fit_cv()``, ``_maybe_save_model_cv()``, and ``_attach_emissions()`` into ``BaseEvaluation``, removing duplicated model-fitting, model-saving, and carbon-tracking boilerplate from ``WithinSessionEvaluation``, ``CrossSessionEvaluation``, and ``CrossSubjectEvaluation`` (:gh:`963` by `Bruno Aristimunha`_)
- Extract ``_load_data()`` helper into ``BaseEvaluation`` to centralize data loading logic (epoch requirement checking and ``paradigm.get_data()`` call) that was duplicated across all three evaluation classes (:gh:`963` by `Bruno Aristimunha`_)
- Extract ``_get_nchan()`` helper into ``BaseEvaluation`` to replace repeated channel count extraction (``X.info["nchan"] if isinstance(X, BaseEpochs) else X.shape[1]``) in all evaluation classes (:gh:`963` by `Bruno Aristimunha`_)
- Move ``_pipeline_requires_epochs()`` from ``evaluations.py`` to ``utils.py`` for shared access by ``BaseEvaluation._load_data()`` (:gh:`963` by `Bruno Aristimunha`_)
- Move ``WithinSessionSplitter`` creation outside the per-session loop in ``WithinSessionEvaluation``, since splitter parameters do not change per session (:gh:`963` by `Bruno Aristimunha`_)
- Add a compile smoke test (``moabb/tests/test_compilation.py``) that validates syntax for all Python files under ``moabb/`` using ``py_compile`` (:gh:`960` by `Bruno Aristimunha`_)
- Add persistent DOI resolution cache (``moabb/tests/doi_cache.json``) for ``test_doi_validation.py`` to avoid network requests on every test run, reducing DOI test time from ~9 minutes to <1 second. Refresh with ``--update-doi-cache`` (:gh:`996` by `Bruno Aristimunha`_)
- Fix ``UtilEvaluation`` test class not discovered by pytest: renamed to ``TestUtilEvaluation`` and replaced ``self.skipTest`` (unittest-only) with ``pytest.skip`` (:gh:`1005` by `Bruno Aristimunha`_)
- Add 282 parametrized tests in ``moabb/tests/test_neural_signatures.py`` covering all five paradigms, HTML generation, template/colorscale utilities, and edge cases for the ``moabb.analysis.neural_signatures`` module (:gh:`1039` by `Bruno Aristimunha`_)

Version 1.4.3 (Stable - PyPi)
-------------------------------

Enhancements
~~~~~~~~~~~~
- Add “Open in Colab” buttons for gallery examples (:gh:`853` by `Bruno Aristimunha`_)
- Refresh docs homepage design and citation visibility (:gh:`853` by `Bruno Aristimunha`_)
- Add ``FixedPipeline`` and ``moabb.datasets.preprocessing.make_fixed_pipeline`` to avoid scikit-learn unfitted pipeline warnings (:gh:`850` by `Bruno Aristimunha`_)

API changes
~~~~~~~~~~~
- None.

Requirements
~~~~~~~~~~~~
- Improve compatibility with Python 3.14 (:gh:`848` by `Bruno Aristimunha`_)

Bugs
~~~~
- Fixing warnings from the latest scikit-learn version within the Preprocessing logic (:gh:`850` by `Bruno Aristimunha`_)
- Fixing compatibility with Scikit-learn 1.8 (:gh:`852` by `Bruno Aristimunha`_)

Code health
~~~~~~~~~~~
- Generate notebooks in docs CI for Colab integration (:gh:`853` by `Bruno Aristimunha`_)


Version 1.4.2
---------------

Enhancements
~~~~~~~~~~~~
- Adding dataset :class:`moabb.datasets.RomaniBF2025ERP` converted to BIDS (:gh:`825` by `Romani Michele`_)
- Improve compute_pvals_perm function (:gh:`818` by `Quentin Barthelemy`_)

Bugs
~~~~
- Fixes the management of include/exclude datasets in :func:`moabb.benchmark`, adds additional verifications (:gh:`834` by `Anton Andreev`_)
- Fixing pagination issue with figshare (:gh:`839` by `Bruno Aristimunha`_)
- Fixes ``SetRawAnnotations`` in case no STIM channel is present (:gh:`838` by `Pierre Guetschel`_ and `Simon Kojima`_)

API changes
~~~~~~~~~~~
- None.



Version  - 1.4
-----------------------
Enhancements
~~~~~~~~~~~~
- Update to pyRiemann 0.9 and numpy 2.0 for improved compatibility (:gh:`789` by `Gregoire Cattan`_ and `Bruno Aristimunha`_)
- Adding :class:`moabb.datasets.Kojima2024A` (:gh:`807` by `Simon Kojima`_)
- Adding :class:`moabb.datasets.Kojima2024B` (:gh:`806` by `Simon Kojima`_)
- Add new dataset :class:`moabb.datasets.BNCI2003_004` dataset (:gh:`811` by `Griffin Keeler`_)
- Added the ability to feed pipelines using a list of dictionaries in :func:`moabb.benchmark` (:gh:`826` by `Anton Andreev`_)

Bugs
~~~~
- Fixing label swapped issue with  :class:`moabb.datasets.Kalunga2016` dataset (:gh:`814` by `Kosei Nakada`_)
- Fix the :class:`moabb.datasets.Dreyer2023` (:gh:`828` by `Simon Kojima`_)

API changes
~~~~~~~~~~~
- None.


Version  - 1.3
--------------------------------------

Enhancements
~~~~~~~~~~~~
- Adding a tutorial for :class:`moabb.evaluations.splitters.WithinSessionSplitter` (:gh:`776` by `Thomas Kooiman`_, `Paul Verhoeven`_, `Jorge Sanmartin Martinez`_, and `Radovan Vodila`_ )
- Adding new motor imagery dataset, Dreyer2023 (:gh:`404` by `Sara Sedlar`_, `Sylvain Chevallier`_ and `Bruno Aristimunha`_)
- Reordering the examples in the documentation (:gh:`706` by `Bruno Aristimunha`_)
- Creating the meta information for the BIDS converted datasets (:gh:`688` by `Bruno Aristimunha`_)
- Adding :class:`moabb.datasets.Beetl2021_A` and :class:`moabb.datasets.Beetl2021_B` (:gh:`675` by `Samuel Boehm`_)
- Adding :class:`moabb.evaluations.splitters.CrossSubjectSplitter` (:gh:`722` by `Bruna Lopes`_ and `Bruno Aristimunha`_)
- Adding :class:`moabb.evaluations.splitters.CrossSessionSplitter` (:gh:`720` by `Bruna Lopes`_ and `Bruno Aristimunha`_)
- Adding :class:`moabb.datasets.base.BaseBIDSDataset` and :class:`moabb.datasets.base.LocalBIDSDataset` (:gh:`724` by `Pierre Guetschel`_)
- Adding :func:`moabb.analysis.plotting.dataset_bubble_plot` plus the corresponding tutorial (:gh:`753` by `Pierre Guetschel`_)
- Adding ``moabb.datasets.utils.plot_all_datasets`` and update the tutorial (:gh:`758` by `Pierre Guetschel`_)
- Improve the dataset model cards in each API page (:gh:`765` by `Pierre Guetschel`_)
- Refactor :class:`moabb.evaluations.CrossSessionEvaluation`, :class:`moabb.evaluations.CrossSubjectEvaluation` and  :class:`moabb.evaluations.WithinSessionEvaluation` to use the new splitter classes (:gh:`769` by `Bruno Aristimunha`_)
- Adding tutorial on using mne-features (:gh:`762` by `Alexander de Ranitz`_, `Luuk Neervens`_, `Charlynn van Osch`_ and `Bruno Aristimunha`_)
- Creating tutorial to expose the pre-processing steps (:gh:`771` by `Bruno Aristimunha`_)
- Add function to auto-generate tables for the paper results documentation page (:gh:`785` by `Lucas Heck`_)
- Improving the Filterbank tutorial and implementing the mutual information selection to reproduce the FilterbankCSP (:gh:`787` by `Bruno Aristimunha`_)
- A tutorial on how to create and use a MOABB dataset from X y (non continuous, epoched) data (:gh:`800` by `Anton Andreev`_)
- Improving the parallel writing of results (:gh:`803` by `Bruno Aristimunha`_)

Bugs
~~~~
- Fix regression in evaluations ignoring ``process_pipeline`` flag (:gh:`774` by `Bruno Aristimunha`_)
- Fix caching issue with incomplete results (:gh:`715` by `Sylvain Chevallier`_)
- Fix learning curve example (:gh:`717` by `Pierre Guetschel`_)
- Pick all data channels in filter preprocessing step (:gh:`729` by `Pierre Guetschel`_)
- Fix CI for permutation testing (:gh:`757` by `Quentin Barthelemy`_)
- Fix download issue with Schirrmeister2017 dataset (:gh:`751` by `Zheyu Yao`_)
- Fix code carbon example code (:gh:`777` by `Amar Enkhbat`_)
- Including the fix_bad_channels for the :class:`moabb.datasets.Stieger2021` (:gh:`783` by `Bruno Aristimunha`_)
- Fix the :class:`moabb.datasets.Wang2016` (:gh:`781` by `Ulysse Durand`_)
- Fix warnings raised when building the documentation (:gh:`784` by `Lucas Heck`_)
- Remove an unnecessary line in the README.md (:gh:`791` by `Lionel Kusch`_)
- Update the dead link about the tutorial of GitHub in CONTRIBUTING.md (:gh:`792` by `Lionel Kusch`_)
- Fix: number of trial per class for PHMD_ML dataset (:gh:`797` by `Gregoire Cattan`_)
- Converting the :class:`moabb.datasets.Zhou2016` to BIDS (:gh:`802` by `Bruno Aristimunha`_)

API changes
~~~~~~~~~~~
- Removing the deep learning module from inside moabb in favour of braindecode integration (:gh:`692` by `Bruno Aristimunha`_ )


Version - 1.2.0
----------------


Enhancements
~~~~~~~~~~~~
- Adding :class:`moabb.evaluations.splitters.WithinSessionSplitter` (:gh:`664` by `Bruna Lopes_`)
- Update version of pyRiemann to 0.7 (:gh:`671` by `Gregoire Cattan`_)
- Add columns definitions in the datasets doc (:gh:`672` by `Pierre Guetschel`_)
- Add ERP CORE datasets :class:`moabb.datasets.erpcore2021.ErpCore2021` dataset (:gh:`627` by `Taha Habib`_)
- Update paths of BIDS cache to better follow the standards. Cache created in previous MOABB versions should still be compatible (:gh:`707` by `Pierre Guetschel`_)

Bugs
~~~~

- Fix Stieger2021 dataset bugs (:gh:`651` by `Martin Wimpff`_)
- Unpinning major version Scikit-learn and numpy (:gh:`652` by `Bruno Aristimunha`_)
- Replacing the func:`numpy.string_` to func:`numpy.bytes_` (:gh:`665` by `Bruno Aristimunha`_)
- Fixing the set_download_dir that was not working when we tried to set the dir more than 10 times at the same time (:gh:`668` by `Bruno Aristimunha`_)
- Creating stimulus channels in :class:`moabb.datasets.Zhou2016` and :class:`moabb.datasets.PhysionetMI` to allow braindecode compatibility (:gh:`669` by `Bruno Aristimunha`_)
- Improving the CI (:gh:`686` by `Bruno Aristimunha`_)
- Making the download test work again (:gh:`693` by `Bruno Aristimunha`_)
- Fix the EpochSelectChannel that caused incorrect channel selection in :doc:`example <auto_examples/advanced_examples/plot_hinss2021_classification>` (:gh:`685` by `AFF`)
- Fixing the logger on the Stieger2021 and Wang2016 dataset (:gh:`693` by `Bruno Aristimunha`_)
- Change the way of creating the path to the folder (:gh:`697` by `Sebastien Velut`_)
- Fixing bug with braindecode and moabb datasets EPFLP300 (:gh:`696` by `Bruno Aristimunha`_)
- Fixing the dataset details for bids conversion (:gh:`698` by `Bruno Aristimunha`_)
- Fixing unit issue and lack of montage with :class:`moabb.datasets.Rodrigues2017`, :class:`moabb.datasets.Rodrigues2017`, :class:`moabb.datasets.castillos2023.BaseCastillos2023`,  :class:`moabb.datasets.castillos2023.BaseCastillos2023`,  :class:`moabb.datasets.Huebner2018`,  :class:`moabb.datasets.Cattan2019_PHMD`, :class:`moabb.datasets.Ofner2017`  (:gh:`700`  `Bruno Aristimunha`_)
- Fix t-test permutation tests (:gh:`684` and :gh:`709` by `Gregoire Cattan`_, `Anton Andreev`_, `Marco Congedo`_ and `Bruno Aristimunha`_)


API changes
~~~~~~~~~~~
- Removing the braindecode module from inside moabb (:gh:`666` by `Bruno Aristimunha`_ )



Version - 1.1.1
----------------

Enhancements
~~~~~~~~~~~~
- Add possibility to use OptunaGridSearch (:gh:`630` by `Igor Carrara`_)
- Add scripts to upload results on PapersWithCode (:gh:`561` by `Pierre Guetschel`_)
- Centralize dataset summary tables in CSV files (:gh:`635` by `Pierre Guetschel`_)
- Add new dataset :class:`moabb.datasets.Liu2024` dataset (:gh:`619` by `Taha Habib`_)
- Add choice to choose the size of time window (by `Sebastien Velut`_)



Bugs
~~~~
- Fix caching in the workflows (:gh:`632` by `Pierre Guetschel`_)

API changes
~~~~~~~~~~~
- Include optuna as soft-dependency in the benchmark function and in the base of evaluation (:gh:`630` by `Igor Carrara`_)



Version - 1.1.0
----------------


Enhancements
~~~~~~~~~~~~

- Add cache option to the evaluation (:gh:`518` by `Bruno Aristimunha`_)
- Option to interpolate channel in paradigms' `match_all` method (:gh:`480` by `Gregoire Cattan`_)
- Add leave k-Subjects out evaluations (:gh:`470` by `Bruno Aristimunha`_)
- Update Braindecode dependency to 0.8 (:gh:`542` by `Pierre Guetschel`_)
- Improve transform function of AugmentedDataset (:gh:`541` by `Quentin Barthelemy`_)
- Add new paper results website (:gh:`556` by `Bruno Aristimunha`_)
- Move cVEP common functions to ``moabb.datasets.utils`` (:gh:`564` :gh:`557` by `Pierre Guetschel`_)
- Normalize c-VEP description tables (:gh:`562` :gh:`566` by `Pierre Guetschel`_ and `Bruno Aristimunha`_)
- Update citation in README (:gh:`573` by `Igor Carrara`_)
- Update pyRiemann dependency (:gh:`577` by `Gregoire Cattan`_)
- Add resting stage Hinss2021 dataset (:gh:`580` by `Gregoire Cattan`_ and `Yash Chauhan`_)
- Expose the `learning` rate parameter in the keras deep learning methods and optimize parameters (:gh:`589` and :gh:`592` by `Bruno Aristimunha`_)
- Updating the braindecode pipelines for the new braindecode version 0.8.1 (:gh:`589` by `Bruno Aristimunha`_)
- Add SSVEP and ERP paradigms to DL pipelines (:gh:`590` by `Pierre Guetschel`_)
- Allow to pass a single pipeline file to ``benchmark`` (:gh:`591` by `Pierre Guetschel`_)
- Add new dataset :class:`moabb.datasets.Stieger2021` (:gh:`604` by `Reinmar Kobler`_ and `Bruno Aristimunha`_)
- Exposing the `drop_rate` for all the deep learning parameters (:gh:`592` by `Bruno Aristimunha`_)
- Add new dataset :class:`moabb.datasets.Rodrigues2017` dataset (:gh:`602` by `Gregoire Cattan`_ and `Pedro L. C. Rodrigues`_)
- Change unittest to pytest (:gh:`618` by `Bruno Aristimunha`_)
- Remove tensorflow import warning (:gh:`622` by `Bruno Aristimunha`_)

Bugs
~~~~

- Fix TRCA implementation for different stimulation freqs and for signal filtering (:gh:522 by `Sylvain Chevallier`_)
- Fix saving to BIDS runs with a description string in their name (:gh:`530` by `Pierre Guetschel`_)
- Fix import of keras BatchNormalization for TF 2.13 and higher (:gh:`544` by `Brian Irvine`_)
- Fix the doc summary tables of :class:`moabb.datasets.Lee2019_SSVEP` (:gh:`548` :gh:`547` :gh:`546` by `Pierre Guetschel`_)
- Fix the doc summary for Castillos2023 dataset (:gh:`561` by `Bruno Aristimunha`_)
- Fix format string receiving incorrect number of args in bids interface (:gh:`563` by `Pierre Guetschel`_)
- Fix number of sessions in doc of :class:`moabb.datasets.Sosulski2019` (:gh:`565` by `Pierre Guetschel`_)
- Fix `code` column of :class:`moabb.datasets.CastillosCVEP100` and :class:`moabb.datasets.CastillosCVEP100` (:gh:`567` by `Pierre Guetschel`_)
- MAINT updating the packages pre-release (:gh:`578` by `Bruno Aristimunha`_)
- Fix mne_bids version incompatibility with mne (:gh:`586` by `Bruna Lopes`_)
- Updating the parameters of the SSVEP_TRCA method (:gh:`589` by `Bruno Aristimunha`_)
- Fix and updating the parameters for the benchmark function (:gh:`588` by `Bruno Aristimunha`_)
- Fix result table display (:gh:`599` by `Sylvain Chevallier`_)
- Fix ``SetRawAnnotations`` setting incorrect annotations when the dataset's interval does not start at 0 (:gh:`607` by `Pierre Guetschel`_)
- Fix download link for GigaDB Cho2017 and Lee2019 datasets (:gh:`621` by `Anton Andreev`_)


API changes
~~~~~~~~~~~

- None


Version - 1.0.0
----------------

Enhancements
~~~~~~~~~~~~

- Adding extra thank you section in the documentation (:gh:`390` by `Bruno Aristimunha`_)
- Adding new script to get the meta information of the datasets (:gh:`389` by `Bruno Aristimunha`_)
- Fixing the dataset description based on the meta information (:gh:`389` and `398` by `Bruno Aristimunha`_ and `Sara Sedlar`_)
- Adding second deployment of the documentation (:gh:`374` by `Bruno Aristimunha`_)
- Adding Parallel evaluation for :func:`moabb.evaluations.WithinSessionEvaluation` , :func:`moabb.evaluations.CrossSessionEvaluation` (:gh:`364` by `Bruno Aristimunha`_)
- Add example with VirtualReality BrainInvaders dataset (:gh:`393` by `Gregoire Cattan`_ and `Pedro L. C. Rodrigues`_)
- Adding saving option for the models (:gh:`401` by `Bruno Aristimunha`_ and `Igor Carrara`_)
- Adding example to load different type of models (:gh:`401` by `Bruno Aristimunha`_ and `Igor Carrara`_)
- Add resting state paradigm with dataset and example (:gh:`400` by `Gregoire Cattan`_ and `Pedro L. C. Rodrigues`_)
- Speeding the augmentation method by 400% with NumPy vectorization  (:gh:`419` by `Bruno Aristimunha`_)
- Add possibility to convert datasets to BIDS, plus :doc:`example <auto_examples/data_management_and_configuration/plot_bids_conversion>` (PR :gh:`408`, PR :gh:`391` by `Pierre Guetschel`_ and `Bruno Aristimunha`_)
- Allow caching intermediate processing steps on disk, plus :doc:`example <auto_examples/data_management_and_configuration/plot_disk_cache>` (PR :gh:`408`, issue :gh:`385` by `Pierre Guetschel`_)
- Restructure the paradigms and datasets to move all preprocessing steps to ``moabb.datasets.preprocessing`` and as sklearn pipelines (PR :gh:`408` by `Pierre Guetschel`_)
- Add :func:`moabb.paradigms.FixedIntervalWindowsProcessing` and :func:`moabb.paradigms.FilterBankFixedIntervalWindowsProcessing`, plus :doc:`example <auto_examples/data_management_and_configuration/plot_fixed_interval_windows>` (PR :gh:`408`, issue :gh:`424` by `Pierre Guetschel`_)
- Define :func:`moabb.paradigms.base.BaseProcessing`, common parent to :func:`moabb.paradigms.base.BaseParadigm` and :func:`moabb.paradigms.BaseFixedIntervalWindowsProcessing` (PR :gh:`408` by `Pierre Guetschel`_)
- Allow passing a fixed processing pipeline to :func:`moabb.paradigms.base.BaseProcessing.get_data` and cache its result on disk (PR :gh:`408`, issue :gh:`367` by `Pierre Guetschel`_)
- Update :func:`moabb.datasets.fake.FakeDataset`'s code to be unique for each parameter combination (PR :gh:`408` by `Pierre Guetschel`_)
- Systematically set the annotations when loading data, eventually using the stim channel (PR :gh:`408` by `Pierre Guetschel`_)
- Allow :func:`moabb.datasets.utils.dataset_search` to search across paradigms ``paradigm=None`` (PR :gh:`408` by `Pierre Guetschel`_)
- Improving the review processing with more pre-commit bots (:gh:`435` by `Bruno Aristimunha`_)
- Add methods ``make_processing_pipelines`` and ``make_labels_pipeline`` to :class:`moabb.paradigms.base.BaseProcessing` (:gh:`447` by `Pierre Guetschel`_)
- Pipelines' digests are now computed from the whole processing+classification pipeline (:gh:`447` by `Pierre Guetschel`_)
- Update all dataset codes to remove white spaces and underscores (:gh:`448` by `Pierre Guetschel`_)
- Add ``moabb.utils.depreciated_alias`` decorator (:gh:`455` by `Pierre Guetschel`_)
- Rename many dataset class names to standardize and deprecate old names (:gh:`455` by `Pierre Guetschel`_)
- Change many dataset codes to match the class names (:gh:`455` by `Pierre Guetschel`_)
- Add ``moabb.datasets.compound_dataset.utils.compound_dataset_list``  (:gh:`455` by `Pierre Guetschel`_)
- Add c-VEP paradigm and Thielen2021 c-VEP dataset (:gh:`463` by `Jordy Thielen`_)
- Add option to plot scores vertically. (:gh:`417` by `Sara Sedlar`_)
- Change naming scheme for runs and sessions to align to BIDS standard (:gh:`471` by `Pierre Guetschel`_)
- Increase the python version to 3.11 (:gh:`470` by `Bruno Aristimunha`_)
- Add match_all method in paradigm to support CompoundDataset evaluation with MNE epochs (:gh:`473` by `Gregoire Cattan`_)
- Automate setting of event_id in compound dataset and add `data_origin` information to the data (:gh:`475` by `Gregoire Cattan`_)
- Add possibility of not saving the model (:gh:`489` by `Igor Carrara`_)
- Add CVEP and BurstVEP dataset from Castillos from Toulouse lab (:gh:`531` by `Sebastien Velut`_)
- Add c-VEP dataset from Thielen et al. 2015 (:gh:`557` by `Jordy Thielen`_)

Bugs
~~~~

- Restore 3 subject from Cho2017 (:gh:`392` by `Igor Carrara`_ and `Sylvain Chevallier`_)
- Correct downloading with VirtualReality BrainInvaders dataset (:gh:`393` by `Gregoire Cattan`_)
- Rename event `subtraction` in :func:`moabb.datasets.Shin2017B` (:gh:`397` by `Pierre Guetschel`_)
- Save parameters of :func:`moabb.datasets.PhysionetMI` (:gh:`403` by `Pierre Guetschel`_)
- Fixing issue with parallel evaluation (:gh:`401` by `Bruno Aristimunha`_ and `Igor Carrara`_)
- Fixing SSLError from BCI competition IV (:gh:`404` by `Bruno Aristimunha`_)
- Fixing ``moabb.datasets.bnci.MNEBNCI.data_path`` that returned the data itself instead of paths (:gh:`412` by `Pierre Guetschel`_)
- Adding ``moabb.datasets.fake`` in the init file to use in braindecode object (:gh:`414` by `Bruno Aristimunha`_)
- Fixing the parallel download issue when the dataset have the same directory (:gh:`421` by `Sara Sedlar`_)
- Fixing fixes the problem with the annotation loading for the P300 datasets Sosulski2019, Huebner2017 and Huebner2018 (:gh:`396` by `Sara Sedlar`_)
- Removing the print in the dataset list (:gh:`423` by `Bruno Aristimunha`_)
- Fixing bug in ``moabb.pipelines.utils_pytorch.BraindecodeDatasetLoader`` where incorrect y was used in transform calls (:gh:`426` by `Gabriel Schwartz`_)
- Fixing one test in ``moabb.pipelines.utils_pytorch.BraindecodeDatasetLoader`` (:gh:`426` by `Bruno Aristimunha`_)
- Fix :func:`moabb.benchmark` overwriting ``include_datasets`` list (:gh:`408` by `Pierre Guetschel`_)
- Fix :func:`moabb.paradigms.base.BaseParadigm` using attributes before defining them  (PR :gh:`408`, issue :gh:`425` by `Pierre Guetschel`_)
- Fix ``FakeImageryParadigm``, ``FakeP300Paradigm`` and ``FakeSSVEPParadigm`` ``is_valid`` methods to only accept the correct datasets (PR :gh:`408` by `Pierre Guetschel`_)
- Fix ``dataset_list`` construction, which could be empty due to bad import order (PR :gh:`449` by `Thomas Moreau`_).
- Fixing dataset downloader from servers with non-http (PR :gh:`433` by `Sara Sedlar`_)
- Fix ``dataset_list`` to include deprecated datasets (PR :gh:`464` by `Bruno Aristimunha`_)
- Fixed bug in ``moabb.analysis.results.get_string_rep`` to handle addresses such as 0x__0A as well (PR :gh:`468` by `Anton Andreev`_)
- Moving the ``moabb.evaluations.grid_search`` to inside the base evaluation (:gh:`487` by `Bruno Aristimunha`_)
- Removing joblib Parallel (:gh:`488` by `Igor Carrara`_)
- Fix case when events specified via ``raw.annotations`` but no events (:gh:`491` by `Pierre Guetschel`_)
- Fix bug in downloading Shin2017A dataset (:gh:`493` by `Igor Carrara`_)
- Fix the cropped option in the dataset preprocessing (:gh:`502` by `Bruno Aristimunha`_)
- Fix bug in :func:`moabb.datasets.utils.dataset_search` with missing cvep paradigm (:gh:`557` by `Jordy Thielen`_)
- Fix mistakes in ``moabb.datasets.thielen2021`` considering wrong docs and hardcoded trial stim channel (:gh:`557` by `Jordy Thielen`_)

API changes
~~~~~~~~~~~

- None


Version - 0.5.0
---------------

Enhancements
~~~~~~~~~~~~
- Speeding the augmentation model (:gh:`365` by `Bruno Aristimunha`_)
- Add VirtualReality BrainInvaders dataset (:gh:`358` by `Gregoire Cattan`_)
- Switch to python-3.8, update dependencies, fix code link in doc, add `code coverage <https://app.codecov.io/gh/NeuroTechX/moabb>`__ (:gh:`315` by `Sylvain Chevallier`_)
- Adding a comprehensive benchmarking function (:gh:`264` by `Divyesh Narayanan`_ and `Sylvain Chevallier`_)
- Add meta-information for datasets in documentation (:gh:`317` by `Bruno Aristimunha`_)
- Add GridSearchCV for different evaluation procedure (:gh:`319` by `Igor Carrara`_)
- Add new tutorial to benchmark with GridSearchCV (:gh:`323` by `Igor Carrara`_)
- Add six deep learning models (Tensorflow), and build a tutorial to show to use the deep learning model (:gh:`326` by `Igor Carrara`_, `Bruno Aristimunha`_ and `Sylvain Chevallier`_)
- Add a augmentation model to the pipeline (:gh:`326` by `Igor Carrara`_)
- Add BrainDecode example (:gh:`340` by `Igor Carrara`_ and `Bruno Aristimunha`_)
- Add Google Analytics to the documentation (:gh:`335` by `Bruno Aristimunha`_)
- Add support to Braindecode classifier (:gh:`328` by `Bruno Aristimunha`_)
- Add CodeCarbon to track emission CO₂ (:gh:`350` by `Igor Carrara`_, `Bruno Aristimunha`_ and `Sylvain Chevallier`_)
- Add CodeCarbon example (:gh:`356` by `Igor Carrara`_ and `Bruno Aristimunha`_)
- Add MsetCCA method for SSVEP classification, parametrise CCA `n_components` in CCA based methods (:gh:`359` by `Emmanuel Kalunga`_ and `Sylvain Chevallier`_)
- Set epochs' `metadata` field in `get_data` (:gh:`371` by `Pierre Guetschel`_)
- Add possibility to use transformers to apply fixed pre-processings before evaluations (:gh:`372` by `Pierre Guetschel`_)
- Add `seed` parameter to `FakeDataset` (:gh:`372` by `Pierre Guetschel`_)

Bugs
~~~~
- Fix circular import with braindecode (:gh:`363` by `Bruno Aristimunha`_)
- Fix bug for MotorImagery when we handle all events (:gh:`327` by `Igor Carrara`_)
- Fixing CI to handle with new deep learning dependencies (:gh:`332` and :gh:`326` by `Igor Carrara`_, `Bruno Aristimunha`_ and `Sylvain Chevallier`_)
- Correct CI error due to isort (:gh:`330` by `Bruno Aristimunha`_)
- Restricting Python <= 3.11 version and adding tensorflow, keras, scikeras, braindecode, skorch and torch, as optional dependence (:gh:`329` by `Bruno Aristimunha`_)
- Fix numpy variable to handle with the new version of python (:gh:`324` by `Bruno Aristimunha`_)
- Correct CI error due to black (:gh:`292` by `Sylvain Chevallier`_)
- Preload Schirrmeister2017 raw files (:gh:`290` by `Pierre Guetschel`_)
- Incorrect event assignation for Lee2019 in MNE >= 1.0.0 (:gh:`298` by `Sylvain Chevallier`_)
- Correct usage of name simplification function in analyze (:gh:`306` by `Divyesh Narayanan`_)
- Fix downloading path issue for Weibo2014 and Zhou2016, numy error in DemonsP300 (:gh:`315` by `Sylvain Chevallier`_)
- Fix unzip error for Huebner2017 and Huebner2018 (:gh:`318` by `Sylvain Chevallier`_)
- Fix n_classes when events set to None (:gh:`337` by `Igor Carrara`_ and `Sylvain Chevallier`_)
- Change n_jobs=-1 to self.n_jobs in GridSearch (:gh:`344` by `Igor Carrara`_)
- Fix dropped epochs issue (:gh:`371` by `Pierre Guetschel`_)
- Fix redundancy website issue (:gh:`372` by `Bruno Aristimunha`_)

API changes
~~~~~~~~~~~

- None

Version - 0.4.6
---------------

Enhancements
~~~~~~~~~~~~

- Add P300 BrainInvaders datasets (:gh:`283` by `Sylvain Chevallier`_)
- Add explicit warning when lambda function are used to parametrize pipelines (:gh:`278` by `Jan Sosulski`_)


Bugs
~~~~

- Correct default path for ERP visualization (:gh:`279` by `Jan Sosulski`_)
- Correct documentation (:gh:`282` and :gh:`284` by `Jan Sosulski`_)



Version - 0.4.5
---------------

Enhancements
~~~~~~~~~~~~

- Progress bars, pooch, tqdm (:gh:`258` by `Divyesh Narayanan`_ and `Sylvain Chevallier`_)
- Adding test and example for set_download_dir (:gh:`249` by `Divyesh Narayanan`_)
- Update to newer version of Schirrmeister2017 dataset (:gh:`265` by `Robin Schirrmeister`_)
- Adding Huebner2017 and Huebner2018 P300 datasets (:gh:`260`  by `Jan Sosulski`_)
- Adding Sosulski2019 auditory P300 datasets (:gh:`266`  by `Jan Sosulski`_)
- New script to visualize ERP on all datasets, as a sanity check (:gh:`261`  by `Jan Sosulski`_)

Bugs
~~~~

- Removing dependency on mne method for PhysionetMI data downloading, renaming runs (:gh:`257` by `Divyesh Narayanan`_)
- Correcting events management in Schirrmeister2017, renaming session and run (:gh:`255` by `Pierre Guetschel`_ and `Sylvain Chevallier`_)
- Switch session and runs in MAMEM1, 2 and 3 to avoid error in WithinSessionEvaluation (:gh:`256` by `Sylvain Chevallier`_)
- Correct doctstrings for the documentation, including Lee2017 (:gh:`256` by `Sylvain Chevallier`_)


Version - 0.4.4
---------------

Enhancements
~~~~~~~~~~~~

- Add TRCA algorithm for SSVEP (:gh:`238` by `Ludovic Darmet`_)

Bugs
~~~~

- Remove unused argument from dataset_search (:gh:`243` by `Divyesh Narayanan`_)
- Remove MNE call to `_fetch_dataset` and use MOABB `_fetch_file` (:gh:`235` by `Jan Sosulski`_)
- Correct doc formatting (:gh:`232` by `Sylvain Chevallier`_)

API changes
~~~~~~~~~~~

- Minimum supported Python version is now 3.7
- MOABB now depends on scikit-learn >= 1.0


Version - 0.4.3
----------------

Enhancements
~~~~~~~~~~~~

- Rewrite Lee2019 to add P300 and SSVEP datasets (:gh:`217` by `Pierre Guetschel`_)

Bugs
~~~~

- Avoid information leakage for MNE Epochs pipelines in evaluation (:gh:`222` by `Sylvain Chevallier`_)
- Correct error in set_download_dir (:gh:`225` by `Sylvain Chevallier`_)
- Ensure that channel order is consistent across dataset when channel argument is specified in paradigm (:gh:`229` by `Sylvain Chevallier`_)

API changes
~~~~~~~~~~~

- ch_names argument added to init of moabb.datasets.fake.FakeDataset (:gh:`229` by `Sylvain Chevallier`_)

Version - 0.4.2
---------------

Enhancements
~~~~~~~~~~~~
- None

Bugs
~~~~
- Correct error when downloading Weibo dataset  (:gh:`212` by `Sylvain Chevallier`_)

API changes
~~~~~~~~~~~
- None

Version - 0.4.1
---------------

Enhancements
~~~~~~~~~~~~
- None

Bugs
~~~~
- Correct path error for first time launch (:gh:`204` by `Sylvain Chevallier`_)
- Fix optional dependencies issues for PyPi (:gh:`205` by `Sylvain Chevallier`_)

API changes
~~~~~~~~~~~
- Remove update_path on all datasets, `update_path` parameter in `dataset.data_path()` is deprecated (:gh:`207` by `Sylvain Chevallier`_)

Version - 0.4.0
---------------

Enhancements
~~~~~~~~~~~~
- Implementation for learning curves (:gh:`155` by `Jan Sosulski`_)
- Adding Neiry Demons P300 dataset (:gh:`156` by `Vladislav Goncharenko`_)
- Coloredlogs removal (:gh:`163` by `Vladislav Goncharenko`_)
- Update for README (:gh:`164` by `Vladislav Goncharenko`_ and `Sylvain Chevallier`_)
- Test all relevant python versions in Github Actions CI (:gh:`167` by `Vladislav Goncharenko`_)
- Adding motor imagery part of the Lee2019 dataset (:gh:`170` by `Ali Abdul Hussain`_)
- CI: deploy docs from CI pipeline  (:gh:`124` by `Erik Bjäreholt`_, `Divyesh Narayanan`_ and `Sylvain Chevallier`_)
- Remove dependencies: WFDB and pyunpack (:gh:`180` and :gh:`188` by `Sylvain Chevallier`_)
- Add support for FigShare API (:gh:`188` by `Sylvain Chevallier`_)
- New download backend function relying on Pooch, handling FTP, HTTP and HTTPS (:gh:`188` by `Sylvain Chevallier`_)
- Complete rework of examples and tutorial (:gh:`188` by `Sylvain Chevallier`_)
- Change default storage location for results: instead of moabb source code directory it is now stored in mne_data (:gh:`188` by `Sylvain Chevallier`_)
- Major update of test (:gh:`188` by `Sylvain Chevallier`_)
- Adding troubleshooting and badges in README (:gh:`189` by `Jan Sosulski`_ and `Sylvain Chevallier`_)
- Use MNE epoch in evaluation (:gh:`192` by `Sylvain Chevallier`_)
- Allow changing of storage location (:gh:`192` by `Divyesh Narayanan`_ and `Sylvain Chevallier`_)
- Deploy docs on moabb.github.io (:gh:`196` by `Sylvain Chevallier`_)
- Broadening subject_list type for :class:`moabb.datasets.base.BaseDataset` (:gh:`198` by `Sylvain Chevallier`_)
- Adding this what's new (:gh:`200` by `Sylvain Chevallier`_)
- Improving cache usage and save computation time in CI (:gh:`200` by `Sylvain Chevallier`_)
- Rewrite Lee2019 to add P300 and SSVEP datasets (:gh:`217` by `Pierre Guetschel`_)


Bugs
~~~~
- Restore basic logging (:gh:`177` by `Jan Sosulski`_)
- Correct wrong type of results dataframe columns (:gh:`188` by `Sylvain Chevallier`_)
- Add ``accept`` arg to acknowledge licence for :func:`moabb.datasets.Shin2017A` and :func:`moabb.datasets.Shin2017B` (:gh:`201` by `Sylvain Chevallier`_)

API changes
~~~~~~~~~~~
- Drop `update_path` from moabb.download.data_path and moabb.download.data_dl


Version 0.3.0
----------------

Enhancements
~~~~~~~~~~~~
- Expose sklearn error_score parameter (:gh:`70` by `Jan Sosulski`_)
- Adds a ``unit_factor`` attribute to base_paradigms (:gh:`72` by `Jan Sosulski`_)
- Allow event lists in P300 paradigm (:gh:`83` by `Jan Sosulski`_)
- Return epochs instead of np.ndarray in process_raw (:gh:`86` by `Jan Sosulski`_)
- Set path for hdf5 files (:gh:`92` by `Jan Sosulski`_)
- Update to MNE 0.21  (:gh:`101` by `Ramiro Gatti`_ and `Sylvain Chevallier`_)
- Adding a baseline correction (:gh:`115` by `Ramiro Gatti`_)
- Adding SSVEP datasets: MAMEM1, MAMEM2, MAMEM3, Nakanishi2015, Wang2016, (:gh:`118` by `Sylvain Chevallier`_, `Quentin Barthelemy`_, and `Divyesh Narayanan`_)
- Switch to GitHub Actions (:gh:`124` by `Erik Bjäreholt`_)
- Allow recording of additional scores/parameters/metrics in evaluation (:gh:`127` and :gh:`128` by `Jan Sosulski`_)
- Fix Ofner2017 and PhysionetMI annotations (:gh:`135` by `Ali Abdul Hussain`_)
- Adding Graz workshop tutorials (:gh:`130` and :gh:`137` by `Sylvain Chevallier`_ and `Lucas Custódio`_)
- Adding pre-commit configuration using isort, black and flake8 (:gh:`140` by `Vladislav Goncharenko`_)
- style: format Python code with black  (:gh:`147` by `Erik Bjäreholt`_)
- Switching to Poetry dependency management (:gh:`150` by `Vladislav Goncharenko`_)
- Using Prettier to format md and yml files (:gh:`151` by `Vladislav Goncharenko`_)


Bugs
~~~~
- Use stim_channels or check annotation when loading files in Paradigm  (:gh:`72` by `Jan Sosulski`_)
- Correct MNE issues (:gh:`76` by `Sylvain Chevallier`_)
- Fix capitalization in channel names of cho dataset  (:gh:`90` by `Jan Sosulski`_)
- Correct failing CI tests (:gh:`100` by `Sylvain Chevallier`_)
- Fix EPFL dataset flat signal sections and wrong scaling (:gh:`104` and :gh:`96` by  `Jan Sosulski`_)
- Fix schirrmeister dataset for Python3.8 (:gh:`105` by `Robin Schirrmeister`_)
- Correct event detection problem and duplicate event error (:gh:`106` by `Sylvain Chevallier`_)
- Fix channel selection in paradigm (:gh:`108` by `Sylvain Chevallier`_)
- Fix upperlimb Ofner2017 error and gdf import problem (:gh:`111` and :gh:`110` by `Sylvain Chevallier`_)
- Fix event_id in events_from_annotations missed (:gh:`112` by `Ramiro Gatti`_)
- Fix h5py>=3.0 compatibility issue (:gh:`138` by `Mohammad Mostafa Farzan`_)
- Python 2 support removal (:gh:`148` by `Vladislav Goncharenko`_)
- Travis-ci config removal (:gh:`149` by `Vladislav Goncharenko`_)

API changes
~~~~~~~~~~~
- None

Version 0.2.1
-------------

Enhancements
~~~~~~~~~~~~
- Add Tikhonov regularized CSP in ``moabb.pipelines.csp`` from the paper (:gh:`60` by `Vinay Jayaram`_)
- update to MNE version 0.19 (:gh:`73` by `Jan Sosulski`_)
- Improve doc building in CI (:gh:`60` by `Sylvain Chevallier`_)

Bugs
~~~~
- Update GigaDB Cho2017 URL (`Pedro L. C. Rodrigues`_ and `Vinay Jayaram`_)
- Fix braininvaders ERP data (`Pedro L. C. Rodrigues`_)
- Replace MNE ``read_montage`` with ``make_standard_montage`` (`Jan Sosulski`_)
- Correct Flake and PEP8 error (`Sylvain Chevallier`_)

API changes
~~~~~~~~~~~
- None


Version 0.2.0
-------------

Enhancements
~~~~~~~~~~~~
- MOABB corresponding to the paper version by `Vinay Jayaram`_ and `Alexandre Barachant`_
- Creating P300 paradigm and BNCI datasets (:gh:`53` by `Pedro L. C. Rodrigues`_)
- Adding EPFL P300 dataset (:gh:`56` by `Pedro L. C. Rodrigues`_)
- Adding BrainInvaders P300 dataset (:gh:`57` by `Pedro L. C. Rodrigues`_)
- Creating SSVEP paradigm and SSVEPExo dataset (:gh:`59` by `Sylvain Chevallier`_)

Bugs
~~~~
- None

API changes
~~~~~~~~~~~
- None

.. _Ethan Davis: https://github.com/davisethan
.. _LiQing: https://github.com/NeuroTechX/moabb/issues?q=LiQing
.. _Zheyu Yao: https://github.com/zyao197
.. _Martin Wimpff: https://github.com/martinwimpff
.. _Reinmar Kobler: https://github.com/rkobler
.. _Gabriel Schwartz: https://github.com/Kaos9001
.. _Sara Sedlar: https://github.com/Sara04
.. _Emmanuel Kalunga: https://github.com/emmanuelkalunga
.. _Gregoire Cattan: https://github.com/gcattan
.. _Anton Andreev: https://github.com/toncho11
.. _Igor Carrara: https://github.com/carraraig
.. _Bruno Aristimunha: https://github.com/bruAristimunha
.. _Meysam Rahimipour: https://github.com/rahimipour-meysam-NeurIPS
.. _Alexandre Barachant: https://github.com/alexandrebarachant
.. _Quentin Barthelemy: https://github.com/qbarthelemy
.. _Erik Bjäreholt: https://github.com/ErikBjare
.. _Sylvain Chevallier: https://github.com/sylvchev
.. _Lucas Custódio: https://github.com/lucascust
.. _Mohammad Mostafa Farzan: https://github.com/m2-farzan
.. _Ramiro Gatti: https://github.com/ragatti
.. _Vladislav Goncharenko: https://github.com/v-goncharenko
.. _Ali Abdul Hussain: https://github.com/AliAbdulHussain
.. _Vinay Jayaram: https://github.com/vinay-jayaram
.. _Divyesh Narayanan: https://github.com/Div12345
.. _Pedro L. C. Rodrigues: https://github.com/plcrodrigues
.. _Robin Schirrmeister: https://github.com/robintibor
.. _Jan Sosulski: https://github.com/jsosulski
.. _Pierre Guetschel: https://github.com/PierreGtch
.. _Ludovic Darmet: https://github.com/ludovicdmt
.. _Thomas Moreau: https://github.com/tommoral
.. _Jordy Thielen: https://github.com/thijor
.. _Sebastien Velut: https://github.com/sebVelut
.. _Brian Irvine: https://github.com/brianjohannes
.. _Bruna Lopes: https://github.com/brunaafl
.. _Yash Chauhan: https://github.com/jiggychauhi
.. _Taha Habib: https://github.com/tahatt13
.. _AFF: https://github.com/allwaysFindFood
.. _Marco Congedo: https://github.com/Marco-Congedo
.. _Samuel Boehm: https://github.com/Samuel-Boehm
.. _Amar Enkhbat: https://github.com/amar-enkhbat
.. _Alexander de Ranitz: https://github.com/alexander-de-ranitz
.. _Luuk Neervens: https://github.com/LuukNeervens
.. _Charlynn van Osch: https://github.com/charlynnvanosch
.. _Paul Verhoeven: https://github.com/PaulusBoskabouter
.. _Thomas Kooiman: https://github.com/jellymace
.. _Jorge Sanmartin Martinez: https://github.com/jorgesanmar
.. _Radovan Vodila: https://github.com/rvodila
.. _Ulysse Durand: https://github.com/UlysseDurand
.. _Lucas Heck: https://github.com/lucas-heck
.. _Simon Kojima: https://github.com/simonkojima
.. _Griffin Keeler: https://github.com/griffinkeeler
.. _Kosei Nakada: https://github.com/ponpopon
.. _Romani Michele: https://github.com/BRomans
.. _Lionel Kusch: https://github.com/lionelkusch
.. _Victor Martinez-Cagigal: https://github.com/vicmarcag
.. _Mateusz Naklicki: https://github.com/luluu9
.. _Matthias Dold: https://github.com/matthiasdold
.. _Davoud Hajhassani: https://github.com/Davoud-Hajhassani
.. _Katelyn Begany: https://github.com/kbegany
.. _Sarthak Tayal: https://github.com/tayal-sarthak
.. _Benedetto Leto: https://github.com/ben9809
.. _Zach Munro: https://github.com/zmunro
.. _sli930: https://github.com/sli930
.. _Emily Schrag: https://github.com/emilyschrag
.. _Bhargav Kowshik: https://github.com/bkowshik
.. _YG-paaleee: https://github.com/YG-paaleee
.. _Grace Xu: https://github.com/grookymonster
.. _copilot-swe-agent: https://github.com/apps/copilot-swe-agent
.. _Danae: https://github.com/dnplchrn
.. _Henrique Lefundes: https://github.com/HenriqueLefundes
.. _Paul-Adrien Graignic: https://github.com/pagraignic-yneuro
.. _Aditya Singh: https://github.com/adityasingh2400
.. _pre-commit-ci: https://github.com/apps/pre-commit-ci
.. _Stanley C.: https://github.com/stanbot8
.. _Azra Bano: https://github.com/azrabano23
.. _Michele Romani: https://github.com/BRomans
.. _Barış Talar: https://github.com/baris-talar
.. _Iain: https://github.com/NotAFlightRisk
.. _Anna Sokolova: https://github.com/ZyntZ
.. _Arthur031221: https://github.com/Arthur031221

.. _Mark Kuang: https://github.com/iis-MarkKuang
.. _lindicaphxag-tech: https://github.com/lindicaphxag-tech

.. _Rızgar Ozan: https://github.com/RizgarOzan
.. _Adam Rolander: https://github.com/AdamRolander
.. _Apoorva Garg: https://github.com/agarg21
.. _Yiheng Li: https://github.com/YihengLi-1
.. _Niklas Kueper: https://github.com/nkueper
.. _Afnan Mojumder: https://github.com/afnan-mojumder
.. _SID-6921: https://github.com/SID-6921
.. _Kalle Mäkelä: https://github.com/kalomak
.. _Sriz Debnath: https://github.com/Srizdebnath
.. _ptlnextdoor: https://github.com/ptlnextdoor
.. _Don Yin: https://github.com/Don-Yin
.. _Morgan Hough: https://github.com/m9h
.. _Aditya Kumar: https://github.com/Aditya-galaxy
.. _Apoorv Saraogee: https://github.com/asaraog
.. _Egbertjing: https://github.com/Egbertjing
.. _Sinhal Joshi: https://github.com/Zephyr4772
.. _Ranjan Sharma: https://github.com/Konseptt
.. _Atomic00725: https://github.com/Atomic00725
.. _Cemil Aydın: https://github.com/aydincemil35-cell
.. _Junye Fang: https://github.com/fjy1009
.. _KrysT4L75: https://github.com/KrysT4L75
