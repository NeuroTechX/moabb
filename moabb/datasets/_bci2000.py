"""Vectorized BCI2000 ``.dat`` reader backed by ``BCI2kReader`` header parsing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


_FORMAT_TO_DTYPE = {"int16": "<i2", "int32": "<i4", "float32": "<f4"}


def open_bci2000(
    reader_cls,
    dat_path: str,
    *,
    max_channels: int | None = None,
    state_names: tuple[str, ...] | None = None,
):
    """Decode a BCI2000 ``.dat`` file via NumPy, passing through test mocks."""
    if getattr(reader_cls, "__module__", "") != "BCI2kReader.BCI2kReader":
        return reader_cls(dat_path)

    from BCI2kReader.FileReader import bcistream

    stream = bcistream(str(dat_path))
    try:
        fmt = _FORMAT_TO_DTYPE[stream.headline.get("DataFormat", "int16")]
        headerlen, nchan, svlen = stream.headerlen, stream.nchan, stream.stateveclen
        sfreq, params = float(stream.samplingfreq_hz), stream.params
        gains, offsets, statedefs = stream.gains, stream.offsets, stream.statedefs
    finally:
        stream.close()

    frame_dt = np.dtype([("sig", fmt, (nchan,)), ("sv", np.uint8, (svlen,))])
    with open(dat_path, "rb") as fh:
        fh.seek(headerlen)
        raw_bytes = fh.read()
    frames = np.frombuffer(
        raw_bytes, dtype=frame_dt, count=len(raw_bytes) // frame_dt.itemsize
    )

    keep = nchan if max_channels is None else min(max_channels, nchan)
    signals = np.array(frames["sig"][:, :keep].T, dtype=np.float32, copy=True)
    if offsets is not None:
        signals -= offsets[:keep]
    if gains is not None:
        signals *= gains[:keep]

    rawstates = frames["sv"].T
    keys = state_names if state_names is not None else tuple(statedefs.keys())
    states = {
        k: (
            np.asarray(statedefs[k]["mult"], dtype=np.float64)
            @ (rawstates[statedefs[k]["slice"], :] & statedefs[k]["mask"])
        )
        .ravel()
        .astype(np.int32)
        for k in keys
    }
    return SimpleNamespace(
        signals=signals, states=states, samplingrate=sfreq, parameters=params
    )
