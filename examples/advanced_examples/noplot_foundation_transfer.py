"""
======================================================
Transfer a Pretrained EEG Encoder to a New Participant
======================================================

This example benchmarks zero-calibration cross-subject transfer on motor
imagery EEG using a pretrained foundation model (:class:`braindecode.models.CBraMod`)
against a classical Riemannian tangent-space baseline on the exact same
held-out participant.

We compare three regimes:

1. **Riemannian baseline** (``Covariances -> TangentSpace -> LogisticRegression``)
   fitted on the source participants.
2. **CBraMod (frozen backbone)**: only the linear classification head is trained
   on the source participants.
3. **CBraMod (fine-tuned)**: the full pretrained encoder and head are fine-tuned
   end-to-end for five epochs.

All three models are evaluated on identical held-out trials from an unseen
participant, reporting accuracy, balanced accuracy, predicted class balance,
parameter footprint, per-trial inference latency, and estimated inference
energy.

Prerequisites
-------------
Install the optional dependencies before running this script locally::

    pip install 'braindecode[hub]==2.1.0' 'codecarbon>=3.3'

.. note::
   The ``braindecode/cbramod-pretrained`` checkpoint was pretrained on TUEG;
   participant overlap with downstream datasets is unknown. Set
   ``CODECARBON_COUNTRY_ISO_CODE`` (ISO-3, e.g. ``USA`` or ``FRA``) to match
   your machine's power grid. Energy estimates for short CPU runs are noisy,
   so we report per-1,000-trial energy and latency alongside accuracy.
"""

# Authors: Bruno Aristimunha <b.aristimunha@gmail.com>
#
# License: BSD (3-clause)

import os
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from braindecode.models import CBraMod
from codecarbon import OfflineEmissionsTracker
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from torch import nn

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery


###############################################################################
# 1. Load Motor Imagery Data for Source and Target Participants
# -------------------------------------------------------------
#
# CBraMod operates on 1-second patches sampled at 200 Hz in units of 100 uV.
# Setting ``tmax = 2.0 - 1 / 200`` yields exactly 400 samples (two complete
# 1-second patches) per trial without silent truncation. We hold out
# participant 4 completely for zero-calibration cross-subject evaluation.

SOURCE_SUBJECTS = [1, 2, 3]
TARGET_SUBJECT = 4
CHANNELS = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]
SFREQ = 200
CHECKPOINT = "braindecode/cbramod-pretrained"
REVISION = "f97752d786867c45e8da6a18c22d2ed542592b6e"
COUNTRY_ISO = os.environ.get("CODECARBON_COUNTRY_ISO_CODE", "FRA")

paradigm = LeftRightImagery(
    channels=CHANNELS, fmin=1, fmax=75, resample=SFREQ, tmax=2.0 - 1.0 / SFREQ
)
dataset = BNCI2014_001(sessions=["0train"])
epochs, labels, meta = paradigm.get_data(
    dataset, subjects=[*SOURCE_SUBJECTS, TARGET_SUBJECT], return_epochs=True
)

# Shape: (n_trials, n_channels, 400), scaled to 100 uV units for CBraMod.
X_uv = epochs.get_data(units="uV")[:, :, : 2 * SFREQ]
X_tensor = torch.tensor(X_uv / 100.0, dtype=torch.float32)
y_np = (labels == "right_hand").astype(np.int64)
y_tensor = torch.tensor(y_np, dtype=torch.long)

train_idx = np.flatnonzero(meta["subject"].isin(SOURCE_SUBJECTS))
test_idx = np.flatnonzero(meta["subject"] == TARGET_SUBJECT)
assert len(train_idx) > 0 and len(test_idx) > 0
assert not np.intersect1d(train_idx, test_idx).size

print(
    f"Source subjects {SOURCE_SUBJECTS}: {len(train_idx)} trials | "
    f"Target subject {TARGET_SUBJECT}: {len(test_idx)} trials | "
    f"Input shape: {tuple(X_tensor.shape[1:])}"
)

###############################################################################
# 2. Inference Measurement Helper
# -------------------------------
#
# To compare classical and neural pipelines fairly on the exact same held-out
# trials, we warm up once, then measure batched inference latency and process
# energy over repeated passes.


def measure_inference(predict_fn, n_trials, repeats=20):
    """Run warm-up and measure inference predictions, latency, and energy."""
    _ = predict_fn()  # warm-up pass
    tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO,
        tracking_mode="process",
        output_methods=[],
        measure_power_secs=1,
        log_level="error",
    )
    tracker.start()
    try:
        t0 = perf_counter()
        for _ in range(repeats):
            preds = predict_fn()
        elapsed_s = perf_counter() - t0
    finally:
        emissions_kg = tracker.stop()

    total_inferences = repeats * n_trials
    energy_kwh = tracker.final_emissions_data.energy_consumed
    return {
        "preds": np.asarray(preds, dtype=np.int64),
        "ms_per_trial": 1e3 * elapsed_s / total_inferences,
        "mwh_per_1k_trials": 1e6 * energy_kwh / total_inferences * 1e3,
        "mg_co2_per_1k_trials": 1e6 * (emissions_kg or 0.0) / total_inferences * 1e3,
    }


###############################################################################
# 3. Classical Riemannian Baseline
# --------------------------------
#
# Fit a standard Ledoit-Wolf covariance + tangent space + logistic regression
# pipeline on the exact same source trials as a reference point.

riemann_pipe = make_pipeline(
    Covariances(estimator="lwf"),
    TangentSpace(),
    LogisticRegression(max_iter=1000, random_state=42),
)
riemann_pipe.fit(X_uv[train_idx], y_np[train_idx])

riemann_perf = measure_inference(
    lambda: riemann_pipe.predict(X_uv[test_idx]), n_trials=len(test_idx), repeats=50
)
riemann_preds = riemann_perf["preds"]

records = [
    {
        "model": "Riemannian (TS + LogReg)",
        "accuracy": accuracy_score(y_np[test_idx], riemann_preds),
        "balanced_accuracy": balanced_accuracy_score(y_np[test_idx], riemann_preds),
        "pred_counts": np.bincount(riemann_preds, minlength=2).tolist(),
        "size_mb": riemann_pipe.named_steps["logisticregression"].coef_.nbytes / 1e6,
        "ms_per_trial": riemann_perf["ms_per_trial"],
        "mwh_per_1k_trials": riemann_perf["mwh_per_1k_trials"],
    }
]

###############################################################################
# 4. Pretrained CBraMod: Frozen Backbone vs. End-to-End Fine-Tuning
# -----------------------------------------------------------------
#
# We load the pinned pretrained checkpoint and reset the classification head.
# When fine-tuning the full encoder (``frozen=False``), we use standard
# exponential moving average BatchNorm (``momentum=0.1``) rather than a
# cumulative average so running statistics track the updated encoder features.
# Only trainable parameters (``requires_grad=True``) are passed to ``AdamW``.


def benchmark_cbramod(frozen, n_epochs=5, batch_size=16, lr=1e-4, repeats=20):
    """Train and evaluate CBraMod with either a frozen or fine-tuned backbone."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CBraMod.from_pretrained(CHECKPOINT, revision=REVISION)
    model.requires_grad_(not frozen)
    model.reset_head(n_outputs=2)
    # Normalize encoder features using source data only.
    bn_momentum = None if frozen else 0.1
    model.final_layer.insert(1, nn.LazyBatchNorm1d(affine=False, momentum=bn_momentum))
    model.to(device)

    X_train = X_tensor[train_idx].to(device)
    y_train = y_tensor[train_idx].to(device)
    X_test = X_tensor[test_idx].to(device)

    # Materialize lazy head parameters before enabling dropout.
    model.eval()
    with torch.no_grad():
        model(X_train[:batch_size])

    model.train(not frozen)
    model.final_layer.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    rng = np.random.default_rng(42)
    for _ in range(n_epochs):
        order = torch.tensor(rng.permutation(len(X_train)), device=device)
        for batch in order.split(batch_size):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(X_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()

    model.eval()

    def _predict():
        with torch.inference_mode():
            logits = torch.cat([model(b) for b in X_test.split(batch_size)])
        assert torch.isfinite(logits).all()
        return logits.argmax(dim=1).cpu().numpy()

    perf = measure_inference(_predict, n_trials=len(test_idx), repeats=repeats)
    preds = perf["preds"]
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    return {
        "model": "CBraMod (Frozen)" if frozen else "CBraMod (Fine-tuned)",
        "accuracy": accuracy_score(y_np[test_idx], preds),
        "balanced_accuracy": balanced_accuracy_score(y_np[test_idx], preds),
        "pred_counts": np.bincount(preds, minlength=2).tolist(),
        "size_mb": size_mb,
        "ms_per_trial": perf["ms_per_trial"],
        "mwh_per_1k_trials": perf["mwh_per_1k_trials"],
    }


for frozen in (True, False):
    records.append(benchmark_cbramod(frozen=frozen))

###############################################################################
# 5. Compare Accuracy, Latency, and Footprint
# -------------------------------------------
#
# Display the side-by-side summary table and visualize accuracy versus
# per-trial inference latency on the held-out participant.

summary = pd.DataFrame(records)
print("\nZero-calibration transfer summary (target subject", TARGET_SUBJECT, "):")
print(summary.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(
    summary["model"],
    summary["balanced_accuracy"],
    color=["#4c72b0", "#55a868", "#c44e52"],
)
axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance")
axes[0].set_ylim(0, 1)
axes[0].set_ylabel("Balanced accuracy")
axes[0].set_title(f"Held-out Subject {TARGET_SUBJECT} Transfer")
axes[0].tick_params(axis="x", rotation=15)
axes[0].legend()

axes[1].bar(
    summary["model"], summary["ms_per_trial"], color=["#4c72b0", "#55a868", "#c44e52"]
)
axes[1].set_ylabel("Inference latency (ms / trial)")
axes[1].set_title("Batched Inference Cost")
axes[1].tick_params(axis="x", rotation=15)

fig.tight_layout()
plt.show()
