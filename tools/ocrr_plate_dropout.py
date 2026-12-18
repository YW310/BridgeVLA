"""Paired local point removal on Denayer's five filtered plate scans.

Use the same perturbations and estimators as ocrr_cranfield_probe.py. Reference
geometry defines a synthetic missing-data region and evaluation, never a mask
provided to an estimator. No additional randomness or simulator is involved.
"""

import argparse
import csv
import json
import sys

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ocrr_cranfield_probe import (
    MODEL_POINTS, PLATE, SEED, TRIALS, fit_opening, opening, opening_error,
    read_scan, refine, sample_model, visible_points,
)


FIELDS = ["scan", "trial", "level", "side", "points", "removed", "method",
          "returned", "hole_lateral_mm", "axis_deg", "shift_mm", "tilt_deg"]


def subsets(scan, reference, target, tangent_frame=None):
    # Project into the tangent plane of the nominal opening. Straight cuts avoid
    # synthesizing a circular edge. Keep the rest of the scan unchanged.
    axes = reference[0] if tangent_frame is None else reference[0] @ tangent_frame
    local = (scan - target[0]) @ axes
    x, z = local[:, 0], local[:, 2]
    window = (np.abs(x) < 45) & (np.abs(z) < 45)
    yield "original", 0, scan
    for level, cut in (("edge", 10), ("half", 0), ("across", -30)):
        for side in (-1, 1):
            yield level, side, scan[~(window & (side*x > cut))]


def evaluate(dataset, index, path, points, center):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["frame"] != "template to source" or meta["name"] != PLATE:
        raise ValueError(f"Unexpected reference in {path}")
    scan = read_scan(dataset / "point_clouds" / "filtered" / f"{path.stem}_Source.ply")
    transform = np.asarray(meta["transformation"][0])
    reference = transform[:3, :3], transform[:3, 3]*1000
    yield from dropout_rows(path.stem, index, scan, reference, points, center)


def dropout_rows(scan_name, index, scan, reference, points, center,
                 opening_at=opening, tangent_frame=None):
    target = opening_at(reference, center)
    variants = list(subsets(scan, reference, target, tangent_frame))
    full = points[:MODEL_POINTS]
    rng = np.random.default_rng([SEED, index, 1])
    offsets = rng.normal(size=(TRIALS, 2, 3))
    offsets /= np.linalg.norm(offsets, axis=2, keepdims=True)
    for trial, (turn, shift) in enumerate(offsets):
        initial = (Rotation.from_rotvec(np.radians(5)*turn).as_matrix() @ reference[0],
                   reference[1] + 5*shift)
        query = opening_at(initial, center)
        visible = visible_points(points, *initial)
        baseline = {}
        for level, side, observed in variants:
            estimates = {"initial": query, "A1": fit_opening(observed, *query)}
            for label, surface in (("B0", full), ("B1", visible),
                                   ("reverse_B0", full), ("reverse_B1", visible)):
                pose = refine(surface, observed, initial, reverse=label.startswith("reverse"))
                estimates[label] = opening_at(pose, center) if pose is not None else None
            for name, estimate in estimates.items():
                if level == "original":
                    baseline[name] = estimate
                error = opening_error(estimate, target, target[1])
                change = opening_error(estimate, baseline[name], target[1])
                yield [scan_name, trial, level, side, len(scan), len(scan)-len(observed),
                       name, int(estimate is not None), *error, *change]


def main(argv=None, stream=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    args = parser.parse_args(argv)
    folder = args.datasets / "ground_truth" / "filtered"
    paths = sorted(folder.glob(f"{PLATE}_*.json"))
    if len(paths) != 5:
        parser.error("Expected five Base-Top_Plate scans")
    scales = {json.loads(p.read_text(encoding="utf-8"))["scale"] for p in paths}
    if len(scales) != 1:
        parser.error("Expected a common scale for the five plate scans")
    model = sample_model(args.datasets / "CAD" / f"{PLATE}.stl", scales.pop(),
                         np.random.default_rng([SEED, 0, 0]))
    writer = csv.writer(sys.stdout if stream is None else stream, lineterminator="\n")
    writer.writerow(FIELDS)
    for index, path in enumerate(paths):
        writer.writerows(evaluate(args.datasets, index, path, *model))


if __name__ == "__main__":
    main()
