"""Short-gap interpolation and smoothing from the original pose project."""
import numpy as np
from scipy.signal import savgol_filter


def runs(mask):
    """Return half-open intervals of consecutive True values."""
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return zip(edges[::2], edges[1::2])


def clean_joint(samples, times, max_gap, window):
    filled = samples.copy()
    missing = ~np.isfinite(filled).all(axis=1)
    for start, end in runs(missing):
        if start == 0 or end == len(filled) or end - start > max_gap:
            continue
        fraction = (times[start:end] - times[start - 1]) / (times[end] - times[start - 1])
        filled[start:end] = filled[start - 1] + fraction[:, None] * (filled[end] - filled[start - 1])
    smooth = filled.copy()
    for start, end in runs(np.isfinite(filled).all(axis=1)):
        if end - start >= window:
            smooth[start:end] = savgol_filter(filled[start:end], window, 2, axis=0, mode="interp")
    return filled, smooth
