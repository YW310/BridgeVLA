"""Add depth-supported coverage to a completed CAM0 reconstruction experiment."""

import argparse
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.OHT.data.rgbd_coverage import (
    RIGID_EXTENSION, STATIC_EXTENSION, historical_depth, recover_rigid, recover_static, surface_links,
)
from finetune.OHT.data.rgbd_reconstruction import build_static_scene, _noise
from tools.reconstruct_oht_rgbd import EpisodeCamera, HOLDOUT, _errors, _reference, _summary


STATIC_OFFSETS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 31, 38, 46, 55)
RIGID_OFFSETS = (1, 2, 3, 4, 6, 8, 11, 14, 18, 22, 27, 33, 39)
RIGID_HOLDOUT = (2, 3, 4, 6, 8, 10, 12, 15)


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _audit(errors):
    return {**_summary(errors), "over_5_mm": int(np.count_nonzero(errors > 5))}


def _historical_model(camera, prior_groups):
    group_times = [(camera.times[group[0]], camera.times[group[-1]]) for group in prior_groups]
    groups = [[int(np.argmin(np.abs(camera.times - t))) for t in np.linspace(a, b, 96)] for a,b in group_times]
    if len(set(i for group in groups for i in group)) != len(groups) * 96:
        raise ValueError("Background intervals must have distinct recorded observations")
    history = np.stack([np.stack([camera.depth(i) for i in group]) for group in groups])
    prior = historical_depth(history)
    previous_history = np.stack([np.stack([camera.depth(i) for i in group]) for group in prior_groups])
    previous = build_static_scene(previous_history, camera.rays, camera.focal)
    old_surface = np.where(np.isfinite(previous.surface.depth), previous.surface.depth, previous.depth)
    static_depth = np.where(np.isfinite(old_surface), old_surface, prior)

    colors = np.zeros((*camera.shape, 3), np.float32)
    appearance = np.zeros_like(colors)
    squared = np.zeros_like(colors)
    mass = np.zeros(camera.shape, np.float32)
    paint_mass = np.zeros(camera.shape, dtype=np.uint16)
    threshold = np.maximum(.0018, 2.8 * _noise(prior))
    for k, group in enumerate(groups):
        for j in np.linspace(0, len(group) - 1, 24, dtype=int):
            sample = history[k,j]
            vote = np.abs(sample - prior) <= threshold
            paint = np.abs(sample - static_depth) <= .0026
            rgb = camera.native_rgb(group[j], sample)
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            colors += rgb * paint[...,None]
            appearance += lab * vote[...,None]
            squared += lab**2 * vote[...,None]
            mass += vote
            paint_mass += paint
    mean = appearance / np.maximum(mass[..., None], 1)
    spread = np.sqrt(np.maximum(0, squared / np.maximum(mass[..., None], 1) - mean**2).sum(axis=2))

    # Colour the displayed geometry from matching captures, including rays only
    # supported by the original background model.
    uncolored = np.isfinite(static_depth) & (paint_mass == 0)
    if uncolored.any():
        for k, group in enumerate(prior_groups):
            for capture, depths in zip(group, previous_history[k]):
                take = uncolored & (np.abs(depths - static_depth) <= .0026)
                if take.any():
                    colors[take] = camera.native_rgb(capture, depths)[take]
                    paint_mass[take] = 1
                    uncolored[take] = False
    colors[uncolored] = [151, 157, 166]
    static_rgb = np.rint(colors / np.maximum(paint_mass[..., None], 1)).astype(np.uint8)
    return prior, groups, mean, spread, mass, static_depth, static_rgb


class RigidProjector:
    """Project prior near-tool measurements through the recorded rigid tool motion."""

    def __init__(self, camera, captures, background, tcp_flange_mm):
        self.camera = camera
        self.background = background
        self.optical_from_base = np.linalg.inv(camera.base_from_depth)
        clock, _, _ = camera.robot_trajectory
        captures = [i for i in captures if clock[0] <= camera.times[i] <= clock[-1]]
        self.poses = dict(zip(captures, camera.base_from_logged_tcp(captures)))
        self.tool = camera.logged_tcp_relative_point(tcp_flange_mm)

    @lru_cache(maxsize=40)
    def observed_part(self, index):
        z = self.camera.depth(index)
        pose = self.poses[index]
        center = pose[:3, :3] @ self.tool + pose[:3, 3]
        optical = self.optical_from_base[:3, :3] @ center + self.optical_from_base[:3, 3]
        xyz = self.camera.rays * z[..., None]
        distance = np.linalg.norm(xyz - optical, axis=2)
        part = (distance <= .058) & (self.background - z > .0038)
        return xyz[part]

    def depth(self, source, target):
        camera = self.camera
        motion = (self.optical_from_base @ self.poses[target] @ np.linalg.inv(self.poses[source])
                  @ camera.base_from_depth)
        points = self.observed_part(source) @ motion[:3, :3].T + motion[:3, 3]
        points = points[(points[:, 2] >= camera.limits[0]) & (points[:, 2] <= camera.limits[1])]
        u, v = np.rint(points[:, :2] / points[:, 2,None] * camera.K.diagonal()[:2] + camera.K[:2,2]).astype(int).T
        h, w = camera.shape
        inside = (v >= 0) & (v < h) & (u >= 0) & (u < w)
        depth = np.full(h * w, np.inf, dtype=np.float32)
        np.minimum.at(depth, v[inside] * w + u[inside], points[inside, 2])
        depth[~np.isfinite(depth)] = np.nan
        return depth.reshape(camera.shape)


def run(baseline, output):
    cv2.setNumThreads(1)
    metrics_file = baseline / "metrics.json"
    source_file = baseline / "reconstructed-cam0.npz"
    previous = json.loads(metrics_file.read_text())
    files = previous["calibration_inputs"]
    for item in files.values():
        if sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Calibration inputs differ from the original reconstruction")
    episode = Path(files["native_depth"]["path"]).parents[2]
    calibration = Path(files["profile_session"]["path"]).parent
    camera = EpisodeCamera(episode, calibration, *previous["range_m"])
    with np.load(source_file, allow_pickle=False) as npz:
        captures = npz["capture_index"].tolist()
        base = npz["depth_z_m"]
        if (str(npz["episode"]) != episode.name or not np.array_equal(npz["native_intrinsics"], camera.K)
                or not np.array_equal(npz["T_ur_base_native_depth"], camera.base_from_depth)):
            raise ValueError("The original reconstruction does not match CAM0 calibration")
    if (min(captures) < max(STATIC_OFFSETS) or max(captures) + max(RIGID_HOLDOUT) >= len(camera.times)
            or max(map(max, previous["background_capture_groups"])) >= min(captures)):
        raise ValueError("Target captures must have earlier model inputs and later audit frames")
    depth, groups, lab, spread, appearance_count, static_depth, static_rgb = _historical_model(
        camera, previous["background_capture_groups"],
    )
    links = surface_links(depth, camera.rays)
    guards = camera.contact_guards(captures, previous["tcp_flange_mm"])
    pose_captures = sorted({i + offset for i in captures for offset in
                            (0, *RIGID_HOLDOUT, *[-j for j in RIGID_OFFSETS])})
    projector = RigidProjector(camera, pose_captures, depth, previous["tcp_flange_mm"])
    distance_factor = np.linalg.norm(camera.rays, axis=2)
    footprint = np.isfinite(static_depth)
    print(f"{int(footprint.sum()):,} displayed static points from {sum(map(len, groups))} historic captures", flush=True)

    rows, extensions, provenance, static_errors, rigid_errors, earlier_errors = [], [], [], [], [], []
    for index, capture in enumerate(captures):
        current = camera.depth(capture)
        full = camera.original_depth(capture)
        old = base[index]
        missing = np.isnan(full) & np.isnan(old)
        observed_color = cv2.cvtColor(camera.native_rgb(capture, np.where(np.isfinite(full), full, depth)),
                                      cv2.COLOR_RGB2LAB).astype(np.float32)
        color_distance = np.linalg.norm(observed_color - lab, axis=2)
        appearance_agrees = (appearance_count >= 4) & (color_distance <= np.minimum(25, 11 + .8 * spread))
        rigid_inputs = [capture-j for j in RIGID_OFFSETS if capture-j in projector.poses]
        if capture in projector.poses and len(rigid_inputs) >= 4:
            rigid_history = np.stack([projector.depth(j, capture) for j in rigid_inputs])
            rigid, paired, agreement = recover_rigid(current, missing, rigid_history, observed_color)
        else:
            rigid, paired, agreement = np.full_like(current, np.nan), 0, 0.
        past = np.stack([camera.depth(capture-j) for j in STATIC_OFFSETS])
        static = recover_static(current, missing & np.isnan(rigid), past, depth, links,
                                tool=guards[capture], appearance_agrees=appearance_agrees)
        codes = np.where(np.isfinite(static), STATIC_EXTENSION, np.where(np.isfinite(rigid), RIGID_EXTENSION, 0)).astype('u1')
        extra = np.where(codes == RIGID_EXTENSION, rigid, static)
        if np.any((codes != 0) & ~missing):
            raise ValueError(f"Unexpected extension over an existing point at capture {capture}")

        reference = _reference(np.stack([camera.depth(capture+j) for j in HOLDOUT]))
        gap = np.isnan(full)
        early = gap & np.isfinite(old)
        before_error = _errors(old, reference, early, distance_factor)
        new_static_error = _errors(static, reference, np.isfinite(static), distance_factor)
        rigid_audit = [capture+j for j in RIGID_HOLDOUT if capture+j in projector.poses]
        if np.isfinite(rigid).any() and len(rigid_audit) >= 4:
            motion_reference = _reference(np.stack([projector.depth(j, capture) for j in rigid_audit]))
            new_rigid_error = _errors(rigid, motion_reference, np.isfinite(rigid), distance_factor)
        else:
            new_rigid_error = np.empty(0, dtype=np.float32)
        radius = ndimage.distance_transform_edt(gap)
        row = {
            "capture": capture, "time_s": float(camera.times[capture]), "raw_points": int(np.isfinite(full).sum()),
            "baseline_recovered": int(early.sum()), "static_added": int(np.isfinite(static).sum()),
            "rigid_added": int(np.isfinite(rigid).sum()), "motion_paired": paired, "motion_agreement": agreement,
            "baseline_6px_inside": int(np.count_nonzero(early & (radius >= 6))),
            "additional_6px_inside": int(np.count_nonzero((codes != 0) & (radius >= 6))),
            "stable_reference_holes": int((gap & np.isfinite(reference)).sum()),
            "static_audit": _audit(new_static_error), "motion_audit": _audit(new_rigid_error),
            "baseline_audit": _audit(before_error),
        }
        rows.append(row)
        extensions.append(extra)
        provenance.append(codes)
        static_errors.append(new_static_error)
        rigid_errors.append(new_rigid_error)
        earlier_errors.append(before_error)
        print(f"{capture} · +{row['static_added']:,} static · +{row['rigid_added']:,} rigid · "
              f"{row['additional_6px_inside']:,} rays at least 6 px inside holes", flush=True)

    np.savez_compressed(output / "coverage-extension.npz", capture_index=np.array(captures),
                        added_depth_z_m=np.stack(extensions), source=np.stack(provenance),
                        static_depth_z_m=static_depth, static_rgb=static_rgb)
    report = {
        "episode": episode.name, "calibration_profile": camera.profile_id, "baseline_directory": str(baseline),
        "baseline_sha256": _hash(source_file), "calibration_inputs": files,
        "preview_capture": previous["preview_capture"], "range_m": previous["range_m"],
        "static_points": int(footprint.sum()), "historic_capture_groups": groups,
        "static_input_offsets": list(STATIC_OFFSETS), "rigid_input_offsets": list(RIGID_OFFSETS),
        "audit_offsets": list(HOLDOUT), "rigid_audit_offsets": list(RIGID_HOLDOUT),
        "source_codes": {STATIC_EXTENSION: "extended_static_history", RIGID_EXTENSION: "rigid_tool_history"},
        "aggregate": dict({key: sum(row[key] for row in rows) for key in (
            "baseline_recovered", "static_added", "rigid_added", "baseline_6px_inside", "additional_6px_inside",
            "stable_reference_holes",
        )}, static_audit=_audit(np.concatenate(static_errors)), motion_audit=_audit(np.concatenate(rigid_errors)),
            baseline_audit=_audit(np.concatenate(earlier_errors))),
        "frames": rows,
    }
    (output / "coverage-metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="previous reconstruct_oht_rgbd run")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".oht-coverage-", dir=args.output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        run(args.baseline.resolve(strict=True), staging)
        if args.output.exists():
            raise FileExistsError(args.output)
        staging.rename(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
