"""
Transfer a pretrained EEG encoder to a new participant
======================================================

Install ``pip install 'braindecode[hub]==2.1.0' 'codecarbon>=3.3'``.
Train a binary readout on participant 1 and test on participant 4 with
zero target calibration. Compare a frozen CBraMod backbone with five epochs
of fine-tuning from the same initial weights. The checkpoint was pretrained
on TUEG. Participant overlap with the pretraining data is unknown.

Set the country to the machine location. Energy estimates for short CPU
runs are noisy. Timing covers batched inference after preprocessing.
"""

from time import perf_counter

import numpy as np
import torch
from braindecode.models import CBraMod
from codecarbon import OfflineEmissionsTracker
from torch import nn

from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery


epochs, labels, meta = LeftRightImagery(
    channels=["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"],
    fmin=1,
    fmax=75,
    resample=200,
    tmax=2,
).get_data(BNCI2014_001(sessions=["0train"]), subjects=[1, 4], return_epochs=True)
# Two complete one-second patches per channel, in units of 100 microvolts.
X = torch.tensor(epochs.get_data(units="uV")[:, :, :400] / 100, dtype=torch.float32)
y = torch.tensor(labels == "right_hand").long()
train = np.flatnonzero(meta.subject == 1)
test = np.flatnonzero(meta.subject == 4)
assert len(train) and len(test) and not np.intersect1d(train, test).size


def benchmark(frozen):
    torch.manual_seed(42)
    model = CBraMod.from_pretrained(
        "braindecode/cbramod-pretrained",
        revision="f97752d786867c45e8da6a18c22d2ed542592b6e",
    )
    model.requires_grad_(not frozen)
    # Standardize the encoder outputs using source data only.
    model.reset_head(n_outputs=2)
    model.final_layer.insert(1, nn.LazyBatchNorm1d(affine=False, momentum=None))
    model.eval()
    with torch.no_grad():
        model(X[train[:12]])  # Initialize the lazy head before any dropout.
    model.train(not frozen)
    model.final_layer.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(42)
    for _ in range(5):
        for batch in torch.tensor(rng.permutation(train)).split(12):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(X[batch]), y[batch]).backward()
            optimizer.step()

    model.eval()
    tracker = OfflineEmissionsTracker(
        country_iso_code="FRA",
        tracking_mode="process",
        output_methods=[],
        measure_power_secs=1,
        log_level="error",
    )
    repeats = 20
    with torch.inference_mode():
        model(X[test[:12]])
        tracker.start()
        try:
            start = perf_counter()
            for _ in range(repeats):
                scores = torch.cat([model(batch) for batch in X[test].split(12)])
            seconds = perf_counter() - start
        finally:
            carbon = tracker.stop()
    assert torch.isfinite(scores).all()
    accuracy = (scores.argmax(1) == y[test]).float().mean().item()
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    print("Predicted class counts", scores.argmax(1).bincount(minlength=2).tolist())
    print(repeats * len(test), "inferences")
    print("Frozen" if frozen else "Fine-tuned", accuracy, size, "parameter bytes")
    print(
        seconds,
        "s",
        tracker.final_emissions_data.energy_consumed,
        "kWh",
        carbon,
        "kg CO2e",
    )


for frozen in (True, False):
    benchmark(frozen)
