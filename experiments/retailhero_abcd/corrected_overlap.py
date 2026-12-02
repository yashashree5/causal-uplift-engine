"""Agreement between the customer rankings produced by different training seeds."""

import numpy as np


def mean_seed_overlaps(rankings, cutoffs):
    """Mean pairwise fraction of the top-k customers shared on a common holdout."""
    rankings = np.asarray(rankings)
    cutoffs = np.asarray(cutoffs)
    if rankings.ndim != 2 or rankings.shape[0] < 2:
        raise ValueError("Expected customer rankings from at least two seeds")
    seed_count, customers = rankings.shape
    if (cutoffs.ndim != 1 or not np.issubdtype(cutoffs.dtype, np.integer)
            or np.any(cutoffs < 1) or np.any(cutoffs > customers)):
        raise ValueError("Cutoffs must be positive integers within the customer holdout")
    permutation = (np.sort(rankings, axis=1) == np.arange(customers)).all()
    if not np.issubdtype(rankings.dtype, np.integer) or not permutation:
        raise ValueError("Each seed must rank each holdout customer once")
    pairs = seed_count * (seed_count - 1) // 2
    overlaps = np.empty(len(cutoffs))
    for i, cutoff in enumerate(cutoffs):
        counts = np.bincount(rankings[:, :cutoff].ravel(), minlength=customers)
        # A customer selected by m seeds is shared by m*(m-1)/2 seed pairs.
        shared = (counts * (counts - 1) // 2).sum(dtype=np.int64)
        overlaps[i] = shared / (pairs * cutoff)
    return overlaps
