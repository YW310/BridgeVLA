"""Paired CAD visibility probe on Denayer et al.'s Cranfield and ModelNet40 scans.

Run with the authors' datasets directory. Output is CSV, one row per estimate.
Distances are in mm and angles in degrees. Initial poses are deliberately
perturbed references, so this measures local refinement, not object detection.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


SEED = 20261218
PLATE = "Base-Top_Plate"
TRIALS = 6
MODEL_POINTS = 4096
MAX_DISTANCE = 12.0
FIELDS = ["scan", "trial", "added_sigma_mm", "method", "visible_points",
          "centroid_mm", "hole_lateral_mm", "axis_deg", "noise_shift_mm", "noise_tilt_deg"]


def read_scan(path):
    """Read the binary XYZ + normals layout distributed in point_clouds/filtered."""
    header, payload = path.read_bytes().split(b"end_header\n", 1)
    lines = header.decode("ascii").splitlines()
    properties = [line for line in lines if line.startswith("property")]
    expected = [f"property double {name}" for name in ("x", "y", "z", "nx", "ny", "nz")]
    if properties != expected or "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"Unexpected PLY format in {path}")
    points = np.frombuffer(payload, dtype="<f8").reshape(-1, 6)[:, :3] * 1000
    if f"element vertex {len(points)}" not in lines or not np.isfinite(points).all():
        raise ValueError(f"Invalid scan in {path}")
    return points


def sample_model(path, scale, rng):
    """Sample a binary STL uniformly about its area centroid, in millimetres."""
    dtype = [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("tag", "<u2")]
    faces = np.fromfile(path, dtype=dtype, offset=84)["vertices"].astype(float)
    return sample_triangles(faces * (1000 / scale), rng)


def sample_triangles(faces, rng):
    """Sample an array of triangles in a rigid object's metric frame (mm)."""
    a, b, c = faces.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    center = np.average(faces.mean(axis=1), axis=0, weights=areas)
    # Dense samples approximate the depth buffer. Only the first MODEL_POINTS
    # take part in ICP, using exactly the same samples in each paired branch.
    indices = rng.choice(len(faces), 131072, p=areas / areas.sum())
    weights = rng.dirichlet(np.ones(3), size=len(indices))
    points = np.einsum("ij,ijk->ik", weights, faces[indices]) - center
    return points, center


def visible_points(points, rotation, translation):
    """Approximate self-visibility at the initial pose in the sensor's -Z frame."""
    camera = points @ rotation.T + translation
    depth = -camera[:, 2]
    if np.any(depth <= 0):
        raise ValueError("Model behind the camera")
    # Choose a virtual focal length giving 1.5 mm per pixel at the model center.
    pixels = np.floor(camera[:, :2] / depth[:, None] * (-translation[2] / 1.5)).astype(int)
    pixels -= pixels.min(axis=0)
    cells = pixels[:, 1] * (pixels[:, 0].max() + 1) + pixels[:, 0]
    front = np.full(cells.max() + 1, np.inf)
    np.minimum.at(front, cells, depth)
    keep = depth[:MODEL_POINTS] <= front[cells[:MODEL_POINTS]] + 2
    return points[:MODEL_POINTS][keep]


def refine(model, scan, pose, *, reverse=False):
    """Point-to-point ICP. Always return the model-to-camera transform."""
    rotation, translation = pose
    target = cKDTree(model if reverse else scan)
    for _ in range(30):
        moving = (scan - translation) @ rotation if reverse else model @ rotation.T + translation
        distances, indices = target.query(moving, distance_upper_bound=MAX_DISTANCE)
        valid = np.isfinite(distances)
        if valid.sum() < 12:
            return None
        if reverse:
            x, y = model[indices[valid]], scan[valid]
        else:
            x, y = model[valid], scan[indices[valid]]
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        u, _, vt = np.linalg.svd((x - x_mean).T @ (y - y_mean))
        if np.linalg.det(vt.T @ u.T) < 0:
            vt[-1] *= -1
        new_rotation = vt.T @ u.T
        new_translation = y_mean - new_rotation @ x_mean
        converged = (np.linalg.norm(new_translation - translation) < 1e-4
                     and np.linalg.norm(new_rotation - rotation) < 1e-6)
        rotation, translation = new_rotation, new_translation
        if converged:
            break
    return rotation, translation


def fit_opening(scan, query, initial_axis):
    """Fit a local plane and a free-radius circle from the observed rim."""
    delta = scan - query
    height = delta @ initial_axis
    radius = np.linalg.norm(delta - height[:, None] * initial_axis, axis=1)
    patch = scan[(radius < 40) & (np.abs(height) < 10)]
    if len(patch) < 30:
        return None
    plane = patch
    for _ in range(4):
        origin = plane.mean(axis=0)
        _, _, basis = np.linalg.svd(plane - origin, full_matrices=False)
        normal = basis[2]
        plane = patch[np.abs((patch - origin) @ normal) < 2.5]
        if len(plane) < 30:
            return None
    center = query - normal * ((query - origin) @ normal)
    xy = (plane - center) @ basis[:2].T
    for _ in range(4):
        # Nearest observed point in each angular sector estimates the inner edge.
        angles = np.arctan2(xy[:, 1], xy[:, 0]) + np.pi
        sectors = np.floor(angles * 48 / (2 * np.pi)).astype(int) % 48
        order = np.argsort(np.linalg.norm(xy, axis=1))
        _, first = np.unique(sectors[order], return_index=True)
        rim = xy[order[first]]
        if len(rim) < 24:
            return None
        radii = np.linalg.norm(rim, axis=1)
        deviation = np.abs(radii - np.median(radii))
        rim = rim[deviation <= max(2.0, 3 * np.median(deviation))]
        if len(rim) < 12:
            return None
        design = np.column_stack((2 * rim, np.ones(len(rim))))
        fit = np.linalg.lstsq(design, (rim**2).sum(axis=1), rcond=None)[0]
        center += basis[:2].T @ fit[:2]
        xy -= fit[:2]
    return center, normal


def opening(pose, model_center):
    # Center of the front rim of the central through-hole in Base-Top_Plate.stl.
    rotation, translation = pose
    rim = np.array([0.0, 20.0, -106.082791]) - model_center
    return rotation @ rim + translation, rotation[:, 1]


def opening_error(estimate, reference, projection_axis):
    if estimate is None or reference is None:
        return "", ""
    point, axis = estimate
    target, direction = reference
    lateral = np.linalg.norm(np.cross(point - target, projection_axis))
    tilt = np.degrees(np.arccos(np.clip(abs(axis @ direction), 0, 1)))
    return lateral, tilt


def evaluate_scan(path, dataset, model, scan_seed):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["frame"] != "template to source":
        raise ValueError(f"Unexpected transform direction in {path}")
    scan = read_scan(dataset / "point_clouds" / "filtered" / f"{path.stem}_Source.ply")
    transform = np.asarray(meta["transformation"][0])
    reference = transform[:3, :3], 1000 * transform[:3, 3]
    yield from evaluate_points(path.stem, scan, model, reference, scan_seed,
                               opening if meta["name"] == PLATE else None)


def evaluate_points(name, scan, model, reference, scan_seed, opening_at=None):
    """The reference maps the area-centred model to a -Z camera, in mm."""
    points, center = model
    full = points[:MODEL_POINTS]
    is_plate = opening_at is not None
    if is_plate:
        reference_hole = opening_at(reference, center)
    rng = np.random.default_rng(scan_seed)
    initial_offsets = rng.normal(size=(TRIALS, 2, 3))
    initial_offsets /= np.linalg.norm(initial_offsets, axis=2, keepdims=True)
    for trial, (turn, shift) in enumerate(initial_offsets):
        initial_rotation = Rotation.from_rotvec(np.radians(5) * turn).as_matrix() @ reference[0]
        initial = initial_rotation, reference[1] + 5 * shift
        visible = visible_points(points, *initial)
        subset = full[rng.choice(len(full), len(visible), replace=False)]
        base_holes = {}
        for sigma in ([0, 2] if is_plate else [0]):
            observed = scan
            if sigma:
                # Synthetic axial noise along each original viewing ray.
                observed = scan * (1 + rng.normal(0, sigma, (len(scan), 1)) / scan[:, 2:3])
            rows = {"initial": initial}
            for label, surface in [("B0", full), ("B1", visible), ("equal_count", subset)]:
                rows[label] = refine(surface, observed, initial)
            rows["reverse_B0"] = refine(full, observed, initial, reverse=True)
            rows["reverse_B1"] = refine(visible, observed, initial, reverse=True)
            if is_plate:
                rows["A1"] = None  # A circle and a normal do not specify a full CAD pose.
            for label, pose in rows.items():
                translation_error = np.linalg.norm(pose[1] - reference[1]) if pose else ""
                hole_errors = ("", "")
                noise_shift = ("", "")
                if is_plate:
                    if label == "A1":
                        fitted = fit_opening(observed, *opening_at(initial, center))
                    else:
                        fitted = opening_at(pose, center) if pose else None
                    hole_errors = opening_error(fitted, reference_hole, reference_hole[1])
                    if sigma:
                        noise_shift = opening_error(fitted, base_holes[label], reference_hole[1])
                    else:
                        base_holes[label] = fitted
                yield [name, trial, sigma, label, len(visible), translation_error,
                       *hole_errors, *noise_shift]


def main(argv=None, stream=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, help="Denayer et al.'s datasets directory")
    parser.add_argument("--plate-only", action="store_true", help="Evaluate only the five plate scans")
    args = parser.parse_args(argv)
    pattern = f"{PLATE}_*.json" if args.plate_only else "*.json"
    files = sorted((args.datasets / "ground_truth" / "filtered").glob(pattern))
    expected = 5 if args.plate_only else 50
    if len(files) != expected:
        parser.error(f"Expected {expected} filtered scans from Denayer et al.'s dataset")
    writer = csv.writer(sys.stdout if stream is None else stream, lineterminator="\n")
    writer.writerow(FIELDS)
    current_name = None
    for index, path in enumerate(files):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["name"] != current_name:
            current_name = meta["name"]
            model = sample_model(args.datasets / "CAD" / f"{current_name}.stl", meta["scale"],
                                 np.random.default_rng([SEED, index, 0]))
        writer.writerows(evaluate_scan(path, args.datasets, model, [SEED, index, 1]))


if __name__ == "__main__":
    main()
