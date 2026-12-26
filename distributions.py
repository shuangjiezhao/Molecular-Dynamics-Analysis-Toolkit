"""Distance distributions that account for the volume available at each distance.

`frames` is any iterable of (points, sites, cell_vectors), one item per
trajectory frame, for example the halide positions, the N positions and the cell.
Both functions return values that are 1 where the points are as dense as if they
were spread evenly over the cell. -kT ln of either one is a PMF.
"""
import warnings

import numpy as np
from scipy.spatial import cKDTree

from utils import apply_periodic_boundaries, periodic_images


def nearest_site_distances(points, sites, cell_vectors):
    """Distance from each point to the nearest site, over all periodic images."""
    cell_vectors = np.asarray(cell_vectors, dtype=float)
    points = apply_periodic_boundaries(points, cell_vectors)
    # Images are only complete up to the cutoff, so repeat with a larger one until all are within it
    cutoff = 8.0
    distances = np.full(len(points), np.inf)
    missing = np.arange(len(points))
    while len(missing):
        tree = cKDTree(periodic_images(sites, cell_vectors, cutoff))
        distances[missing] = tree.query(points[missing], distance_upper_bound=cutoff)[0]
        missing = np.flatnonzero(np.isinf(distances))
        cutoff *= 2
    return distances


def radial_distribution(frames, r_max=10.0, bins=100):
    """Radial distribution function g(r) of the points around the sites.

    Counts all periodic images, so r_max may be larger than half the cell.
    Returns the bin centers, g(r), the outer bin edges, and the average number
    of sites around a point up to each outer edge (the coordination number).
    """
    edges = np.linspace(0, r_max, bins + 1)
    counts = np.zeros(bins)
    expected = np.zeros(bins)
    num_points = 0
    shell_volumes = 4 / 3 * np.pi * np.diff(edges ** 3)
    for points, sites, cell_vectors in frames:
        cell_vectors = np.asarray(cell_vectors, dtype=float)
        tree = cKDTree(apply_periodic_boundaries(points, cell_vectors))
        images = cKDTree(periodic_images(sites, cell_vectors, r_max))
        counts += np.diff(tree.count_neighbors(images, edges))
        expected += len(points) * len(sites) / abs(np.linalg.det(cell_vectors)) * shell_volumes
        num_points += len(points)
    if num_points == 0:
        raise ValueError("No frames to analyze")
    return (edges[:-1] + edges[1:]) / 2, counts / expected, edges[1:], np.cumsum(counts) / num_points


def warn_if_volume_uncertain(reference_counts, samples):
    """Warn if a visited bin has so few random points that its volume shifts the PMF by about 0.1 kcal/mol."""
    uncertain = np.sum((np.asarray(samples) > 0) & (np.asarray(reference_counts) < 36))
    if uncertain:
        warnings.warn(f"The volume of {uncertain} visited bins is known to less than 17%, which is 0.1 kcal/mol at 300 K. "
                      "Increase num_reference, or use wider bins")


def proximal_distribution(frames, bins=50, num_reference=500_000, seed=0):
    """Density of the points against the distance to their nearest site.

    The volume at each distance has no formula when many sites share the space,
    so it is measured with num_reference evenly spread random points, which are
    analyzed in the same way. Returns the bin centers and the relative density, which
    is NaN where no random point was found, because the volume is not known there.
    """
    frames = [(points, sites, np.asarray(cell, dtype=float)) for points, sites, cell in frames]
    if not frames:
        raise ValueError("No frames to analyze")
    random = np.random.default_rng(seed)
    per_frame = max(1, num_reference // len(frames))
    distances = np.concatenate([nearest_site_distances(*frame) for frame in frames])
    reference = np.concatenate([
        nearest_site_distances(random.random((per_frame, 3)) @ cell, sites, cell) for _, sites, cell in frames])

    edges = np.linspace(0, distances.max(), bins + 1) if np.isscalar(bins) else np.asarray(bins)
    samples = np.histogram(distances, edges)[0]
    reference_counts = np.histogram(reference, edges)[0]
    warn_if_volume_uncertain(reference_counts, samples)
    available = np.where(reference_counts > 0, reference_counts / len(reference), np.nan)
    density = samples / len(distances) / available
    return (edges[:-1] + edges[1:]) / 2, density
