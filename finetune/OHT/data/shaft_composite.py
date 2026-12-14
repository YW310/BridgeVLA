"""Composite measured fixed-shaft surfaces into an insertion sequence."""

import numpy as np
from scipy import ndimage


SHAFT_SOURCE = 9


def shaft_surface(points, center, direction, extent, radius):
    """Select observed cylinder and tip points within the measured axial extent."""
    offset = points - center
    along = offset @ direction
    radial = np.linalg.norm(offset - along[..., None] * direction, axis=-1)
    bounds = np.sort((extent - center) @ direction)
    in_length = (along >= bounds[0] - .0025) & (along <= bounds[1] + .0025)
    wall = np.abs(radial - radius) < .0028
    tip = (np.abs(along - bounds[0]) <= .0028) & (radial < radius + .0028)
    return in_length & (wall | tip), along


def composite_shaft(measured, reconstructed, static, shaft, along, appearance_error):
    """Copy measured static depth where the shaft is visible and a ray needs repair.

    The axial coordinates increase from the tip toward the mounting face. A
    foreground surface overlapping the shaft may have holes of its own. The
    supported leading edge bounds the hidden part during this insertion.
    """
    available = np.isfinite(reconstructed)
    missing = ~np.isfinite(measured)
    candidate = shaft & missing & (~available | (reconstructed > static + .0035))
    nearest = np.fmin(measured, reconstructed)
    foreground = np.isfinite(static) & (nearest < static - .0045)
    overlap = shaft & foreground
    votes = ndimage.convolve(overlap.astype(np.uint8), np.ones((5, 5), dtype=np.uint8), mode="constant")
    supported_front = overlap & (votes >= 5)
    has_occluder = np.count_nonzero(supported_front) >= 8
    near_front = ndimage.maximum_filter(foreground, size=9 if has_occluder else 5)

    # Keep a margin behind the observed front edge, including holes in the
    # foreground component, without suppressing the rest of the fixed shaft.
    if has_occluder:
        boundary = np.quantile(along[supported_front], .98) + .0035
        hidden = near_front | (along <= boundary)
    else:
        hidden = near_front
    agrees = appearance_error <= (38 if has_occluder else 55)
    use = candidate & ~hidden & agrees
    return np.where(use, static, np.nan), overlap, candidate & hidden
