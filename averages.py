"""Averages of time series, with errors that account for frames that are not independent."""
import warnings

import numpy as np


def block_average(values, weights=None, min_blocks=10):
    """Return the weighted average of a time series and its standard error.

    Frames that are close in time are similar, so the usual error (standard
    deviation / sqrt(frames)) is too small. Here the series is divided into
    blocks, and the error is computed from the block sums. It grows with the block
    size until the blocks are independent (Flyvbjerg and Petersen, J. Chem. Phys.
    91, 461, 1989). The largest error with at least min_blocks blocks is returned.
    """
    values = np.asarray(values, dtype=float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    if len(values) != len(weights) or np.any(weights < 0) or not weights.sum() > 0:
        raise ValueError("weights must be positive numbers, one for each value")
    values = np.where(weights > 0, values, 0.0)
    if not np.all(np.isfinite(values)):
        raise ValueError("Some values are not numbers")
    average = np.sum(values * weights) / weights.sum()
    if len(values) < 2 * min_blocks:
        return average, np.nan

    deviations = weights * (values - average)
    errors = []
    size = 1
    while len(values) // size >= min_blocks:
        num_blocks = len(values) // size
        sums = deviations[:num_blocks * size].reshape(num_blocks, size).sum(axis=1)
        used = weights[:num_blocks * size].sum()
        if used > 0:
            errors.append(np.sqrt(num_blocks * np.var(sums, ddof=1)) / used)
        size *= 2
    error = max(errors)
    if len(errors) > 3 and errors[-1] == error and errors[-1] > 1.25 * errors[-2]:
        warnings.warn("The error still grows with the block size, so the trajectory is too short for a reliable error")
    return average, error
