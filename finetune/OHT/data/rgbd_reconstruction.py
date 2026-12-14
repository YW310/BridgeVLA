"""Reconstruct a fixed depth camera's visible surfaces using metric surface elements."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


SOURCE_NAMES = {
    0: "unobserved", 1: "measured", 2: "local_surface", 3: "temporal_surface",
    4: "temporal_fill", 5: "geometric_fill",
}


@dataclass
class Surface:
    depth: np.ndarray
    normal: np.ndarray
    error: np.ndarray


@dataclass
class StaticScene:
    depth: np.ndarray
    surface: Surface


@dataclass
class Reconstruction:
    depth: np.ndarray
    temporal_baseline: np.ndarray
    source: np.ndarray
    fill_protected: np.ndarray


def _noise(z):
    return np.clip(.00045 + .006 * z * z, .00045, .0016)


def _consensus(frames, minimum, fraction, groups=None):
    valid = np.isfinite(frames)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        median = np.nanmedian(frames, axis=0)
    residual = frames - median
    radius = np.clip(2.8 * _noise(median), .00155, .0032)
    agrees = valid & (np.abs(residual) <= radius)
    count = agrees.sum(axis=0)
    stable = (count >= minimum) & (count >= fraction * valid.sum(axis=0))
    if groups is not None:
        by_period = agrees.reshape(groups, -1, *median.shape).sum(axis=1)
        stable &= np.count_nonzero(by_period >= 4, axis=0) >= 3
    weight = np.where(agrees, np.maximum(.05, 1 - (residual / radius) ** 2), 0)
    mean = (weight * np.nan_to_num(residual)).sum(axis=0) / np.maximum(weight.sum(axis=0), 1e-8)
    return np.where(stable, median + mean, np.nan).astype(np.float32)


def _plane(points, weights):
    total = np.maximum(weights.sum(axis=1), 1e-8)
    center = np.einsum("nk,nkj->nj", weights, points) / total[:, None]
    centered = points - center[:, None, :]
    covariance = np.einsum("nk,nki,nkj->nij", weights, centered, centered)
    values, vectors = np.linalg.eigh(covariance / total[:, None, None])
    return center, vectors[..., 0], values


def fit_surface(depth, rays, focal_px):
    """Fit robust tangent planes to metric 3D neighbors and intersect the input rays."""
    indices = np.flatnonzero(np.isfinite(depth))
    result = Surface(np.full_like(depth, np.nan), np.zeros_like(rays), np.full_like(depth, np.nan))
    if len(indices) < 8:
        return result

    z = depth.ravel()[indices]
    bearings = rays.reshape(-1, 3)[indices]
    points = bearings * z[:, None]
    tree = cKDTree(points)
    planes = result.normal.reshape(-1, 3)
    for start in range(0, len(z), 12288):
        selected = slice(start, start + 12288)
        anchors = points[selected]
        distances, neighbors = tree.query(anchors, k=min(28, len(z)), workers=4)
        radius = np.clip(.0008 + 5.3 * z[selected] / focal_px, .0018, .010)
        weights = np.maximum(0, 1 - (distances / radius[:, None]) ** 2).astype(np.float32)
        offsets = points[neighbors] - anchors[:, None, :]
        center, normal, _ = _plane(offsets, weights)
        deviation = np.abs(np.einsum("nki,ni->nk", offsets - center[:, None, :], normal))
        cutoff = np.maximum(.00065, 2.4 * _noise(z[selected]))
        weights *= np.maximum(0, 1 - (deviation / cutoff[:, None]) ** 2) ** 2
        center, normal, variance = _plane(offsets, weights)

        ray = bearings[selected]
        dot = np.einsum("ni,ni->n", normal, ray)
        facing = np.abs(dot) >= .33
        divisor = np.where(facing, dot, 1)
        shift = np.einsum("ni,ni->n", normal, center) / divisor
        rms = np.sqrt(np.maximum(0, variance[:, 0])) / np.abs(divisor)
        noise = _noise(z[selected])
        seen = (
            (np.count_nonzero(weights > .04, axis=1) >= 8) & facing
            & (variance[:, 1] >= .028 * radius ** 2)
            & (variance[:, 0] <= .23 * variance[:, 1])
            & (rms <= 1.4 * noise) & (np.abs(shift) <= 2.7 * noise)
        )
        target = indices[selected][seen]
        result.depth.flat[target] = (z[selected] + shift)[seen]
        planes[target] = normal[seen] * np.where(dot[seen, None] > 0, -1, 1)
        result.error.flat[target] = rms[seen]
    return result


def build_static_scene(history, rays, focal_px):
    """Keep only depth modes observed across at least three separated periods."""
    groups, frames = history.shape[:2]
    if groups < 3 or frames < 4 or history.shape[2:] != rays.shape[:2]:
        raise ValueError("Expected three or more periods of calibrated fixed-camera depth")
    minimum = max(12, (groups * frames + 2) // 3)
    depth = _consensus(history.reshape(-1, *rays.shape[:2]), minimum, .76, groups)
    return StaticScene(depth, fit_surface(depth, rays, focal_px))


def _visible_gaps(current, depth, blocked, near_depth):
    """Require current evidence around a historic surface before restoring it."""
    match = np.abs(current - depth) <= np.maximum(.0021, 2.6 * _noise(depth))
    count = ndimage.uniform_filter(match.astype(np.float32), size=13, mode="constant") * 169
    distance = ndimage.distance_transform_edt(~match)
    return (
        np.isnan(current) & np.isfinite(depth) & ~blocked
        & (count >= 13) & (distance <= 6.5)
        & (near_depth >= depth - np.maximum(.0045, 4.5 * _noise(depth)))
    )


def _cast_surfel_patches(surface, anchor, rays, candidates, near_depth, color):
    """Raycast across small gaps using compatible surfels surrounding the ray."""
    height, width = candidates.shape
    directions = np.array([[-1, -1], [-1, 0], [-1, 1], [0, 1],
                           [1, 1], [1, 0], [1, -1], [0, -1]])
    offsets = (directions[:, None] * np.array([1, 2, 3, 4, 6, 8])[None, :, None]).reshape(-1, 2)
    diagonal = (0, 2, 4, 6)
    out = np.full_like(surface.depth, np.nan)
    normals = surface.normal
    plane_offset = np.einsum("hwi,hwi->hw", normals, rays) * surface.depth
    ys, xs = np.nonzero(candidates)
    for start in range(0, len(ys), 4096):
        y = ys[start:start + 4096]
        x = xs[start:start + 4096]
        iy = y[:, None] + offsets[None, :, 0]
        ix = x[:, None] + offsets[None, :, 1]
        in_frame = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
        iy, ix = iy.clip(0, height - 1), ix.clip(0, width - 1)
        donor_normal = normals[iy, ix]
        ray = rays[y, x]
        dot = np.einsum("nki,ni->nk", donor_normal, ray)
        valid = in_frame & anchor[iy, ix] & (dot < -.33)
        predicted = plane_offset[iy, ix] / np.where(valid, dot, 1)
        donor = rays[iy, ix] * surface.depth[iy, ix, None]
        displacement = ray[:, None, :] * predicted[..., None] - donor
        valid &= np.einsum("nki,nki->nk", displacement, displacement) <= .0085 ** 2
        if color is not None:
            contrast = color[iy, ix] - color[y, x, None]
            valid &= np.einsum("nki,nki->nk", contrast, contrast) <= 26 ** 2

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            median = np.nanmedian(np.where(valid, predicted, np.nan), axis=1)
        tolerance = np.maximum(.0009, 1.65 * _noise(median))
        agrees = valid & (np.abs(predicted - median[:, None]) <= tolerance[:, None])
        # Each diagonal must have nearby support, so a plane cannot extend out from one side.
        surrounded = agrees.reshape(len(y), 8, -1)[:, diagonal].any(axis=2).all(axis=1)
        count = agrees.sum(axis=1)
        mean_normal = np.einsum("nk,nki->ni", agrees.astype(np.float32), donor_normal)
        coherent_normals = np.linalg.norm(mean_normal, axis=1) >= .96 * count
        okay = surrounded & (count >= 8) & (count == valid.sum(axis=1)) & coherent_normals
        okay &= near_depth[y, x] >= median - np.maximum(.0038, 4 * _noise(median))
        out[y[okay], x[okay]] = (np.where(agrees, predicted, 0).sum(axis=1) / np.maximum(count, 1))[okay]
    return out


def _enclosed_surfaces(depth, anchor, rays, protected, recent, static, color):
    """Reconstruct enclosed gaps from a robust plane fitted to their 3D perimeter."""
    height, width = depth.shape
    out = np.full_like(depth, np.nan)
    labels, _ = ndimage.label(np.isnan(depth), structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    for number, (row, col) in enumerate(ndimage.find_objects(labels), 1):
        if (sizes[number] > 900 or row.start < 4 or col.start < 4
                or row.stop + 4 > height or col.stop + 4 > width):
            continue
        window = np.s_[row.start - 4:row.stop + 4, col.start - 4:col.stop + 4]
        hole = labels[window] == number
        if np.any(hole & protected[window]):
            continue
        ring = ndimage.binary_dilation(hole, iterations=4) & ~hole
        donors = ring & anchor[window]
        if donors.sum() < max(15, .43 * ring.sum()):
            continue
        points = rays[window][donors] * depth[window][donors, None]
        center = points.mean(axis=0)
        relative = points - center
        distance = np.linalg.norm(relative, axis=1)
        if np.median(distance) > .012 or distance.max() > .026:
            continue
        _, normal, _ = _plane(relative[None], np.ones((1, len(points)), dtype=np.float32))
        sigma = float(_noise(center[2]))
        deviation = np.abs(relative @ normal[0])
        weight = np.maximum(0, 1 - (deviation / max(.001, 2.8 * sigma)) ** 2) ** 2
        shift, normal, variance = _plane(relative[None], weight[None])
        normal = normal[0]
        plane_center = center + shift[0]
        donor_rays = rays[window][donors]
        donor_angle = donor_rays @ normal
        if np.any(np.abs(donor_angle) < .35) or variance[0, 1] < .00045 ** 2:
            continue
        error = np.abs((points - plane_center) @ normal / donor_angle)
        good = error <= max(.0009, 1.65 * sigma)
        if good.mean() < .91 or np.quantile(error, .95) > max(.0017, 2.45 * sigma):
            continue
        boundary_y, boundary_x = np.nonzero(donors)
        target_y, target_x = np.nonzero(hole)
        ry = boundary_y[good] - target_y.mean()
        rx = boundary_x[good] - target_x.mean()
        sectors = (ry >= 0).astype(int) * 2 + (rx >= 0)
        if np.bincount(sectors, minlength=4).min() < 3:
            continue

        target_rays = rays[window][hole]
        angle = target_rays @ normal
        depth_hat = (plane_center @ normal) / np.where(np.abs(angle) >= .35, angle, np.nan)
        target_points = target_rays * depth_hat[:, None]
        okay = np.isfinite(depth_hat) & (depth_hat > 0)
        okay &= (depth_hat >= points[:, 2].min() - .0015) & (depth_hat <= points[:, 2].max() + .0015)
        near, nearest = cKDTree(points[good]).query(target_points[okay], k=min(5, good.sum()))
        acceptable = np.zeros(len(okay), dtype=bool)
        acceptable[okay] = near[:, 0] < .010
        if color is not None:
            target_color = color[window][hole][okay]
            source_color = color[window][donors][good][nearest]
            contrast = np.linalg.norm(source_color - target_color[:, None], axis=-1)
            acceptable[okay] &= (contrast <= 23).sum(axis=1) >= 3
        for historical in (recent, static):
            previous = historical[window][hole]
            acceptable &= ~np.isfinite(previous) | (np.abs(depth_hat - previous) <= max(.0018, 2.7 * sigma))
        out[window][target_y[acceptable], target_x[acceptable]] = depth_hat[acceptable]
    return out


def reconstruct(current, past, static, rays, focal_px, *, protect=None, color=None):
    """Refine measured points and recover supported gaps without crossing moving surfaces.

    Inputs are native optical Z in metres, NaN for absent samples, and unit-Z
    camera rays. `past` contains only earlier captures, newest first. `protect`
    marks pixels near the moving tool where gap filling is suppressed. Optional
    `color` is a co-sampled float Lab image used to reject edge-crossing patches.
    """
    if len(past) < 4 or past.shape[1:] != current.shape or rays.shape != (*current.shape, 3):
        raise ValueError("Expected a calibrated depth grid and at least four preceding frames")
    recent = _consensus(past, 4, .78)
    stable = static.depth
    static_delta = current - stable
    recent_delta = current - recent
    conflict = (np.abs(static_delta) > np.maximum(.0037, 4 * _noise(stable)))
    changed = np.abs(past[:4] - current) > np.maximum(.0036, 4 * _noise(current))
    recent_motion = ndimage.maximum_filter((changed.sum(axis=0) >= 2), size=5)
    static_motion = ndimage.maximum_filter(conflict, size=5)
    near_depth = ndimage.minimum_filter(np.where(np.isfinite(current), current, np.inf), size=5)
    protected = recent_motion | static_motion
    tool = np.zeros(current.shape, dtype=bool) if protect is None else protect
    protected |= tool

    static_match = (np.abs(static_delta) <= np.maximum(.0024, 3.2 * _noise(stable))) & ~protected
    recent_match = (np.abs(recent_delta) <= np.maximum(.0019, 2.7 * _noise(recent))) & ~recent_motion & ~tool
    cross_conflict = np.abs(recent - stable) > np.maximum(.0032, 3.7 * _noise(stable))
    static_fill = _visible_gaps(current, stable, protected | cross_conflict, near_depth)
    recent_fill = _visible_gaps(current, recent, protected, near_depth) & ~static_fill

    temporal = current.copy()
    temporal[recent_match] += .68 * (recent - current)[recent_match]
    same_surface = recent_match & (np.abs(recent - stable) <= np.maximum(.0017, 2.4 * _noise(stable)))
    target = np.where(same_surface, .72 * recent + .28 * stable, stable)
    temporal[static_match] = current[static_match] + .82 * (target - current)[static_match]
    temporal[static_fill] = stable[static_fill]
    temporal[recent_fill] = recent[recent_fill]

    local = fit_surface(current, rays, focal_px)
    depth = temporal.copy()
    source = np.isfinite(current).astype(np.uint8)
    source[static_match | recent_match] = 3
    source[static_fill | recent_fill] = 4
    static_plane = static.surface.depth
    good_static = (static_match | static_fill) & (np.abs(static_plane - stable) <= 1.7 * _noise(stable))
    surface_weight = np.clip(.62 - .35 * static.surface.error / _noise(stable), .20, .62)
    refined_static = temporal + surface_weight * (static_plane - stable)
    # Use a surface correction only if it preserves agreement with recent data.
    use_plane = good_static & (~np.isfinite(recent) | (np.abs(refined_static - recent) <= np.abs(temporal - recent)))
    depth[use_plane] = refined_static[use_plane]
    good_local = np.isfinite(local.depth) & ~good_static & ~tool
    delta = np.clip(local.depth - current, -1.8 * _noise(current), 1.8 * _noise(current))
    local_only = good_local & (source == 1)
    depth[local_only] += .76 * delta[local_only]
    source[local_only] = 2
    mixed = (good_local & (source == 3) & (np.abs(local.depth - temporal) <= 1.4 * _noise(current))
             & (np.abs(local.depth - recent) <= np.abs(temporal - recent)))
    depth[mixed] += .45 * (local.depth - temporal)[mixed]

    anchor = ((static_match & good_static) | (recent_match & np.isfinite(local.depth))) & ~protected
    enclosed = _enclosed_surfaces(depth, anchor, rays, protected, recent, stable, color)
    recovered = np.isfinite(enclosed)
    depth[recovered] = enclosed[recovered]
    source[recovered] = 5

    anchor = static_match & good_static
    spacing = ndimage.distance_transform_edt(~anchor)
    candidates = np.isnan(depth) & ~protected & (spacing <= 5)
    geometry = _cast_surfel_patches(static.surface, anchor, rays, candidates, near_depth, color)
    new = np.isfinite(geometry)
    depth[new] = geometry[new]
    source[new] = 5
    return Reconstruction(depth, temporal, source, protected)
