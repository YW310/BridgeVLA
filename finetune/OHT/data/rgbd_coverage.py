"""Observation-supported coverage extensions for native OHT depth grids."""

import warnings

import numpy as np
from scipy import ndimage

from .rgbd_reconstruction import _noise


STATIC_EXTENSION = 6
RIGID_EXTENSION = 7


def historical_depth(history):
    """Fuse repeated returns in separated periods, including intermittent returns."""
    groups, captures, height, width = history.shape
    if groups < 3 or captures < 5:
        raise ValueError("Static coverage needs at least three recorded time windows")
    result = np.full((height, width), np.nan, dtype=np.float32)
    for row in range(0, height, 20):
        window = np.s_[row:row + 20, :]
        stack = history[:, :, window[0], :]
        samples = stack.reshape(-1, *stack.shape[2:])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            median = np.nanmedian(samples, axis=0)
        residual = samples - median
        radius = np.clip(2.5 * _noise(median), .00135, .0027)
        valid = np.isfinite(samples)
        agrees = valid & (np.abs(residual) <= radius)
        votes = agrees.sum(axis=0)
        periods = (agrees.reshape(stack.shape).sum(axis=1) >= 5).sum(axis=0)
        stable = (votes >= 22) & (votes >= .76 * valid.sum(axis=0)) & (periods >= 3)
        weights = np.where(agrees, np.maximum(.05, 1 - (residual / radius) ** 2), 0).astype(np.float32)
        correction = (np.nan_to_num(residual) * weights).sum(axis=0) / np.maximum(weights.sum(axis=0), 1)
        result[window] = np.where(stable, median + correction, np.nan)
    return result


def surface_links(depth, rays):
    """Measure neighboring distances on a 3D surface, cutting links at jumps."""
    xyz = rays * depth[..., None]
    vertical = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)
    horizontal = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    return tuple(np.where((step > 0) & (step <= .0035), step, np.inf) for step in (vertical, horizontal))


def _surface_distance(seeds, allowed, links, limit):
    vertical, horizontal = links
    distance = np.where(seeds, 0, np.inf).astype(np.float32)
    for _ in range(32):
        extended = distance.copy()
        np.minimum(extended[1:], distance[:-1] + vertical, out=extended[1:])
        np.minimum(extended[:-1], distance[1:] + vertical, out=extended[:-1])
        np.minimum(extended[:, 1:], distance[:, :-1] + horizontal, out=extended[:, 1:])
        np.minimum(extended[:, :-1], distance[:, 1:] + horizontal, out=extended[:, :-1])
        extended[~allowed | (extended > limit)] = np.inf
        if np.array_equal(extended, distance):
            break
        distance = extended
    return distance


def recover_static(current, missing, past, depth, links, *, tool, appearance_agrees, limit=.012):
    """Restore visible historic surfaces using a bounded 3D path to live measurements."""
    tolerance = _noise(depth)
    difference = current - depth
    matches = np.abs(difference) <= np.maximum(.00155, 2.3 * tolerance)
    disagreement = np.abs(difference) >= np.maximum(.0038, 4.2 * tolerance)
    blocked = tool | ndimage.maximum_filter(disagreement, size=5)
    past_delta = past - depth
    deviations = np.abs(past_delta)
    evidence = np.count_nonzero(deviations <= np.maximum(.0017, 2.5 * tolerance), axis=0)
    recent_conflict = np.count_nonzero(deviations[:8] > np.maximum(.0038, 4.3 * tolerance), axis=0)
    nearer_in_history = np.count_nonzero(past_delta < -.006, axis=0)
    nearest_live = ndimage.minimum_filter(np.where(np.isfinite(current), current, np.inf), size=15)
    possible_occlusion = nearest_live < depth - .0068
    blocked |= (nearer_in_history >= 2) | ((evidence < 3) & (possible_occlusion | (nearer_in_history > 0)))
    eligible = np.isfinite(depth) & ~blocked & (recent_conflict <= 2)
    confidence = appearance_agrees | (evidence >= 5)
    seeds = matches & eligible
    allowed = eligible & (seeds | confidence | (evidence >= 3))
    distance = _surface_distance(seeds, allowed, links, limit)
    use = missing & eligible & confidence & (distance <= limit)
    return np.where(use, depth, np.nan)


def recover_rigid(current, missing, history, lab):
    """Accept reprojected near-tool returns only when they match the live part."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        center = np.nanmedian(history, axis=0)
    agrees = np.abs(history - center) <= .0016
    count = agrees.sum(axis=0)
    supported = (count >= 4) & (count >= .75 * np.isfinite(history).sum(axis=0))
    shared = supported & np.isfinite(current)
    discrepancy = np.abs(current - center)
    matches = shared & (discrepancy <= .0019)
    paired = int(shared.sum())
    fraction = float(matches.sum() / max(1, paired))
    recovered = np.full_like(current, np.nan)
    if paired < 900 or fraction < .90:
        return recovered, paired, fraction
    conflict = ndimage.maximum_filter(shared & (discrepancy > .0037), size=5)
    spacing, nearest = ndimage.distance_transform_edt(~matches, return_indices=True)
    neighborhood = ndimage.uniform_filter(matches.astype(np.float32), size=15) * 225
    color = np.linalg.norm(lab - lab[tuple(nearest)], axis=2)
    nearest_depth = ndimage.minimum_filter(np.where(np.isfinite(current), current, np.inf), size=5)
    keep = (missing & supported & ~conflict & (spacing <= 4.5) & (neighborhood >= 24)
            & (color <= 28) & (nearest_depth >= center - .0048))
    recovered[keep] = center[keep]
    return recovered, paired, fraction
