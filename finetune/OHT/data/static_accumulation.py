"""Causal fixed-view background estimates from repeated calibrated depth returns."""

import numpy as np


def observation_block(raw, scale, limits):
    """Summarize a short block with a stable, farther depth mode on each ray."""
    _, height, width = raw.shape
    depth = np.full((height, width), np.nan, dtype=np.float32)
    count = np.zeros((height, width), dtype=np.uint16)
    for row in range(0, height, 32):
        region = np.s_[row:row + 32, :]
        values = raw[:, region[0], :].astype(np.float32) * scale
        valid = (values >= limits[0]) & (values <= limits[1])
        observed = valid.sum(axis=0)
        ranked = np.sort(np.where(valid, values, np.inf), axis=0)
        rank = (3 * np.maximum(0, observed - 1) // 4)[None]
        candidate = np.take_along_axis(ranked, rank, axis=0)[0]
        radius = .00130 + .0035 * np.minimum(candidate, limits[1]) ** 2
        agrees = valid & (np.abs(values - candidate) <= radius)
        support = agrees.sum(axis=0)
        confidence = (support >= 5) & (support >= .60 * observed)
        depth[region] = np.where(confidence, np.where(agrees, values, 0).sum(axis=0) / np.maximum(support, 1), np.nan)
        count[region] = np.where(confidence, support, 0)
    return depth, count


def repeatable_background(modes, weights, end_time, eligible):
    """Choose candidates with independent repeat observations and free-space checks."""
    indices = np.flatnonzero(eligible)
    flat_modes = modes.reshape(len(modes), -1)
    flat_weights = weights.reshape(len(weights), -1)
    estimate = np.full(eligible.shape, np.nan, dtype=np.float32)
    witness = np.zeros(eligible.shape, dtype=np.uint16)
    periods = np.floor(np.asarray(end_time) / 6).astype(int)
    times = np.asarray(end_time)[:, None]
    for start in range(0, len(indices), 4096):
        pixels = indices[start:start + 4096]
        z = flat_modes[:, pixels]
        w = flat_weights[:, pixels]
        observed = np.isfinite(z)
        total = observed.sum(axis=0)
        ordered = np.sort(np.where(observed, z, np.inf), axis=0)
        best = np.full(len(pixels), np.nan, dtype=np.float32)
        best_support = np.zeros(len(pixels), dtype=np.uint16)
        for percentile in (.5, .8, .95):
            rank = (np.maximum(total - 1, 0) * percentile).astype(int)
            mode = ordered[rank, np.arange(len(pixels))]
            finite_mode = np.isfinite(mode)
            mode = np.where(finite_mode, mode, 0)
            difference = z - mode
            agrees = np.abs(difference) <= .0017 + .0020 * mode**2
            votes = agrees.sum(axis=0)
            raw_votes = np.where(agrees, w, 0).sum(axis=0)
            first = np.where(agrees, times, np.inf).min(axis=0)
            last = np.where(agrees, times, -np.inf).max(axis=0)
            era_votes = sum(agrees[periods == period].any(axis=0) for period in np.unique(periods))
            farther = difference > .0055
            contradiction = farther.sum(axis=0)
            reliable = (finite_mode & (votes >= 5) & (raw_votes >= 28) & (era_votes >= 3)
                        & (last - first >= 12.) & (contradiction <= np.maximum(2, .12 * votes)))
            candidate = (np.where(agrees, z, 0) * w).sum(axis=0) / np.maximum(raw_votes, 1)
            use = reliable & (~np.isfinite(best) | (candidate > best))
            best[use] = candidate[use]
            best_support[use] = np.minimum(raw_votes[use], np.iinfo(np.uint16).max)
        estimate.flat[pixels] = best
        witness.flat[pixels] = best_support
    return estimate, witness


def spatially_supported(existing, proposed, rays):
    """Require a measured 3D neighborhood for newly accepted background rays."""
    height, width = existing.shape
    mask = np.isfinite(proposed)
    depth = np.where(mask, proposed, existing)
    xyz = depth[..., None] * rays
    padded = np.pad(xyz, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan)
    neighbors = np.zeros(depth.shape, dtype=np.uint8)
    limit = .0021 + .012 * depth
    for y, x in ((0, 2), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1),
                 (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (4, 2)):
        difference = padded[y:y+height, x:x+width] - xyz
        neighbors += np.einsum("hwi,hwi->hw", difference, difference) <= limit**2
    return mask & (neighbors >= 4)
