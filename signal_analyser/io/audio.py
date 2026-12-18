"""Audio file loading without importing project data directories."""

from __future__ import annotations

import numpy as np
import soundfile as sf


def imp(
    file_name: str,
    start_s: float = 0,
    dur_s: float = 0,
    dtype: str = "float64",
    mono: bool = False,
):
    """Load an audio segment and return samples, sample rate, and time values."""
    info = sf.info(file_name)
    fs = info.samplerate
    frames = -1 if dur_s == 0 else int(dur_s * fs)
    data, _ = sf.read(
        file_name,
        start=int(start_s * fs),
        frames=frames,
        dtype=dtype,
    )
    if mono and data.ndim > 1:
        data = data.mean(axis=1)
    t = np.arange(len(data)) / fs
    return data, fs, t
