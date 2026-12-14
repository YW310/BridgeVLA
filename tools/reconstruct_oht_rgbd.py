"""Reconstruct CAM0 from an extracted OHT episode and evaluate held-out depth.

The output depths use native optical Z in metres. The organized point clouds
and example PLY files use UR Base XYZ in metres. NaN means no recovered point.
"""

import argparse
from functools import cached_property, lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation, Slerp
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.OHT.data.geometry import transform_matrix, validate_intrinsics
from finetune.OHT.data.real_rgbd import _sdk_intrinsics
from finetune.OHT.data.rgbd_reconstruction import SOURCE_NAMES, StaticScene, build_static_scene, fit_surface, reconstruct


CAMERA = "camera_0"
HISTORY = (1, 2, 3, 4, 6, 9, 13, 18)
HOLDOUT = (3, 4, 5, 7, 10, 12, 15)
WINDOWS = ((10, 24), (54, 68), (93, 112), (126, 141))


def _json(path):
    return json.loads(path.read_bytes())


class EpisodeCamera:
    def __init__(self, episode, profile, near, far):
        self.episode = episode
        self.directory = episode / "camera" / CAMERA
        self.limits = (near, far)
        acquisition_file = self.directory / "calibration.json"
        acquisition = _json(acquisition_file)
        depth = acquisition["depth"]
        session_file = profile / "session.json"
        session = _json(session_file)
        alias, = [key for key, spec in session["cameras"].items() if spec["physical_camera"] == CAMERA]
        self.profile_id = session["id"]
        self.teleop = _json(episode / "teleop" / "summary.json")
        installed = self.teleop["installation_configuration"]["runtime_settings"]["calibration"]["profile"]
        if self.profile_id != installed:
            raise ValueError(f"Episode records calibration {installed}, but {profile} is {self.profile_id}")
        if (session["robot"]["base_frame"] != "UR base" or acquisition["depth_aligned_to_color"]
                or np.any(depth["coeffs"])):
            raise ValueError("Expected native, undistorted CAM0 depth and a UR Base calibration")
        self.scale = float(acquisition["depth_scale_m_per_unit"])
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid native depth scale")
        self.K = _sdk_intrinsics(depth)
        self.focal = min(self.K[0, 0], self.K[1, 1])
        self.shape = depth["height"], depth["width"]
        y, x = np.indices(self.shape, dtype=np.float32)
        self.rays = np.stack(((x - self.K[0, 2]) / self.K[0, 0], (y - self.K[1, 2]) / self.K[1, 1],
                              np.ones_like(x)), axis=-1).astype(np.float32)

        rgb_file = profile / "configs" / f"{alias}_intrinsics.yaml"
        rgb = yaml.safe_load(rgb_file.read_text())
        if (rgb["camera_name"] != alias or rgb["distortion_model"] != "plumb_bob"
                or (rgb["height"], rgb["width"]) != (acquisition["color"]["height"], acquisition["color"]["width"])):
            raise ValueError("RGB intrinsics do not match this camera and capture resolution")
        self.color_shape = rgb["height"], rgb["width"]
        self.K_color = validate_intrinsics(np.array(rgb["K"]).reshape(3, 3))
        self.distortion = np.array(rgb["D"], dtype=np.float64)
        if self.distortion.shape != (5,) or not np.isfinite(self.distortion).all():
            raise ValueError("Expected five fitted Brown-Conrady coefficients")
        native = acquisition["depth_to_color"]
        self.color_from_depth = np.eye(4)
        self.color_from_depth[:3, :3] = np.array(native["rotation"]).reshape(3, 3, order="F")
        self.color_from_depth[:3, 3] = native["translation_m"]
        transform_matrix(self.color_from_depth, "episode depth to RGB")
        mount_file = profile / "output" / f"T_base_{alias}.json"
        mount = _json(mount_file)
        if (mount["name"] != f"T_base_{alias}" or mount["units"] != "meters"
                or mount["convention"] != "T_target_source (point_target = T @ point_source)"):
            raise ValueError("Expected RGB optical to UR Base in metric units")
        base_from_color = transform_matrix(mount["matrix"], "profile RGB to UR Base")
        self.base_from_depth = base_from_color @ self.color_from_depth
        self.files = {
            usage: {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
            for usage, path in zip(("native_depth", "profile_session", "fitted_rgb", "rgb_mount"),
                                   (acquisition_file, session_file, rgb_file, mount_file))
        }

        with (self.directory / "frames.jsonl").open() as stream:
            self.frames = [json.loads(line) for line in stream]
        if [item["index"] for item in self.frames] != list(range(len(self.frames))):
            raise ValueError("Expected sequential camera capture indices")
        serial = str(session["cameras"][alias]["contract"]["serial"])
        if any(str(item["serial"]) != serial for item in self.frames):
            raise ValueError("Native camera serial differs from the installation calibration")
        self.zero = _json(episode / "recording_start.json")["started_monotonic_ns"]
        self.times = (np.array([item["host_receipt_monotonic_ns"] for item in self.frames]) - self.zero) * 1e-9

    @lru_cache(maxsize=48)
    def original_depth(self, index):
        path = self.directory / self.frames[index]["depth_file"]
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if encoded is None or encoded.shape != self.shape or encoded.dtype != np.uint16:
            raise ValueError(f"Unexpected native depth image at {path}")
        z = encoded.astype(np.float32) * self.scale
        z[encoded == 0] = np.nan
        z.setflags(write=False)
        return z

    @lru_cache(maxsize=48)
    def depth(self, index):
        z = self.original_depth(index).copy()
        z[(z < self.limits[0]) | (z > self.limits[1])] = np.nan
        return z

    def world(self, depth):
        xyz = self.rays * depth[..., None]
        return (xyz @ self.base_from_depth[:3, :3].T + self.base_from_depth[:3, 3]).astype(np.float32)

    def native_rgb(self, index, depth):
        path = self.directory / self.frames[index]["rgb_file"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != self.color_shape:
            raise ValueError(f"Unexpected RGB image at {path}")
        # A nominal distance is sufficient for colour guidance at missing rays.
        # Existing and exported points always project at their actual depth.
        xyz = self.rays * np.where(np.isfinite(depth), depth, .25)[..., None]
        xyz = xyz @ self.color_from_depth[:3, :3].T + self.color_from_depth[:3, 3]
        x, y = (xyz[..., :2] / xyz[..., 2, None]).transpose(2, 0, 1)
        r2 = x * x + y * y
        k1, k2, p1, p2, k3 = self.distortion
        scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = self.K_color[0, 0] * (x * scale + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + self.K_color[0, 2]
        v = self.K_color[1, 1] * (y * scale + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + self.K_color[1, 2]
        image = cv2.remap(bgr, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @cached_property
    def robot_trajectory(self):
        time, pose = [], []
        with (self.episode / "index.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["valid"] and row["ur"] is not None and row["ur"]["pose"] is not None:
                    time.append((row["host_monotonic_ns"] - self.zero) * 1e-9)
                    pose.append(row["ur"]["pose"])
        time, pose = np.array(time), np.array(pose)
        if len(time) < 2 or np.any(np.diff(time) <= 0):
            raise ValueError("Expected a strictly ordered sequence of valid robot poses")
        return time, pose[:, :3], Slerp(time, Rotation.from_rotvec(pose[:, 3:]))

    def base_from_logged_tcp(self, captures):
        time, xyz, orientation = self.robot_trajectory
        query = self.times[np.asarray(captures, dtype=np.intp)]
        if query.min() < time[0] or query.max() > time[-1]:
            raise ValueError("Valid robot poses do not cover the requested CAM0 captures")
        transform = np.broadcast_to(np.eye(4), (*query.shape, 4, 4)).copy()
        transform[..., :3, :3] = orientation(query.ravel()).as_matrix().reshape(*query.shape, 3, 3)
        transform[..., :3, 3] = np.stack([np.interp(query, time, v) for v in xyz.T], axis=-1)
        return transform

    def logged_tcp_relative_point(self, tcp_offset_mm):
        offset = np.array(self.teleop["tcp_offset"])
        return Rotation.from_rotvec(offset[3:]).inv().apply(np.asarray(tcp_offset_mm) * .001 - offset[:3])

    def contact_guards(self, captures, tcp_offset_mm):
        # Convert the recorded TCP pose to the user's flange-relative point.
        tool = self.logged_tcp_relative_point(tcp_offset_mm)
        sample_ids = np.maximum(0, np.asarray(captures)[:, None] - np.array([0, 6, 18]))
        poses = self.base_from_logged_tcp(sample_ids)
        point = poses[..., :3, 3] + poses[..., :3, :3] @ tool
        optical = (point - self.base_from_depth[:3, 3]) @ self.base_from_depth[:3, :3]
        bearings = self.rays / np.linalg.norm(self.rays, axis=-1, keepdims=True)
        result = {}
        for capture, sweep in zip(captures, optical):
            along = np.einsum("hwi,ki->hwk", bearings, sweep)
            distance_sq = np.einsum("ki,ki->k", sweep, sweep) - along ** 2
            result[capture] = np.any((along > 0) & (distance_sq < .045 ** 2), axis=-1)
        return result


def _reference(frames):
    measured = np.isfinite(frames)
    low = np.where(measured, frames, np.inf).min(axis=0)
    high = np.where(measured, frames, -np.inf).max(axis=0)
    consistent = (measured.sum(axis=0) >= 4) & (high - low <= .002)
    reference = np.full_like(frames[0], np.nan)
    reference[consistent] = np.nanmedian(frames[:, consistent], axis=0)
    return reference


def _summary(values):
    if not len(values):
        return {"n": 0, "mae_mm": None, "p95_mm": None, "within_2mm_pct": None}
    return {"n": len(values), "mae_mm": float(values.mean()), "p95_mm": float(np.quantile(values, .95)),
            "within_2mm_pct": float(100 * (values <= 2).mean())}


def _errors(value, reference, mask, distance_factor):
    mask = mask & np.isfinite(value) & np.isfinite(reference)
    return np.abs(value[mask] - reference[mask]) * distance_factor[mask] * 1000


def _erase_blocks(raw, reference, protected, rng):
    reliable = np.isfinite(reference) & (np.abs(raw - reference) <= .002) & ~protected
    mask = np.zeros(raw.shape, dtype=bool)
    for size in (5, 7, 11):
        footprint = ndimage.minimum_filter(reliable, size=size, mode="constant", cval=0)
        points = np.argwhere(footprint)
        radius = size // 2
        added = 0
        for y, x in rng.permutation(points):
            patch = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
            if mask[patch].any():
                continue
            mask[patch] = True
            added += 1
            if added == 16:
                break
    return mask


def _ply(path, xyz, rgb):
    valid = np.isfinite(xyz).all(axis=-1)
    vertices = np.empty(int(valid.sum()), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"] = xyz[valid]
    vertices["rgb"] = rgb[valid]
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment UR Base XYZ in metres\n"
        f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def _figure(path, rgb, raw, depth, source, time):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), layout="constrained", facecolor="#f6f7f9")
    images = [np.where(np.isfinite(z)[..., None], rgb, [17, 24, 33]).astype(np.uint8) for z in (raw, depth)]
    overlay = (images[1] * .57).astype(np.uint8)
    overlay[source == 4] = [32, 210, 223]
    overlay[source == 5] = [255, 177, 64]
    original_count, final_count = int(np.isfinite(raw).sum()), int(np.isfinite(depth).sum())
    titles = [f"Raw CAM0 · {original_count:,} points", f"Reconstructed · {final_count:,} points",
              f"Recovered rays · {final_count - original_count:,} added"]
    for ax, display, title in zip(axes, [*images, overlay], titles):
        ax.imshow(display)
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    fig.suptitle(f"OHT workcell at {time:.3f} s   ·   Cyan = temporal support   ·   Gold = 3D surface inference",
                 fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args, output):
    cv2.setNumThreads(1)
    camera = EpisodeCamera(args.episode.resolve(strict=True), args.calibration.resolve(strict=True), args.near, args.far)
    windows = args.background_window or WINDOWS
    if any(start >= end or start < camera.times[0] or end > camera.times[-1] for start, end in windows):
        raise ValueError("Every background interval must lie inside the camera recording")
    groups = [[int(np.argmin(np.abs(camera.times - t))) for t in np.linspace(start, end, 12)]
              for start, end in windows]
    history_captures = {index for group in groups for index in group}
    if len(history_captures) != len(groups) * 12:
        raise ValueError("Background capture intervals must produce distinct samples")
    first = max(history_captures) + max(HISTORY) + 1
    last = len(camera.times) - max(HOLDOUT) - 1
    captures = sorted(set(args.captures or np.linspace(first, last, 16, dtype=int).tolist()))
    if not captures or captures[0] < first or captures[-1] > last:
        raise ValueError(f"Choose captures between {first} and {last} for disjoint background history and holdout")
    preview = captures[len(captures) // 2] if args.preview_capture is None else args.preview_capture
    if preview not in captures:
        raise ValueError("Preview capture must be included in the requested captures")

    past_frames = np.stack([np.stack([camera.depth(i) for i in group]) for group in groups])
    static = build_static_scene(past_frames, camera.rays, camera.focal)
    del past_frames
    guards = camera.contact_guards(captures, args.tcp_flange_mm)
    ray_distance = np.linalg.norm(camera.rays, axis=-1)
    print(f"{int(np.isfinite(static.depth).sum()):,} stable rays from {len(history_captures)} background frames", flush=True)
    rows, original, dense, provenance, baseline = [], [], [], [], []
    aggregate = {}
    trial_indices = set(np.linspace(0, len(captures) - 1, min(4, len(captures)), dtype=int))
    rng = np.random.default_rng(8493)
    for number, i in enumerate(captures):
        raw = camera.depth(i)
        past = np.stack([camera.depth(i - offset) for offset in HISTORY])
        rgb = camera.native_rgb(i, raw)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        result = reconstruct(raw, past, static, camera.rays, camera.focal, protect=guards[i], color=lab)
        reference = _reference(np.stack([camera.depth(i + offset) for offset in HOLDOUT]))
        observed = np.isfinite(raw)
        paired = observed & (np.abs(raw - reference) <= .005)
        missing = ~observed & np.isfinite(reference)
        methods = {"raw": raw, "temporal": result.temporal_baseline, "reconstruction": result.depth}
        recovered = ~observed & np.isfinite(result.depth)
        if np.any(observed & ~np.isfinite(result.depth)) or np.any(recovered & result.fill_protected):
            raise RuntimeError(f"Reconstruction violated observation or visibility invariants at capture {i}")
        metrics = {
            "capture": i, "time_s": float(camera.times[i]), "raw_points": int(observed.sum()),
            "reference_visible_holes": int(missing.sum()),
            "source_counts": {name: int((result.source == k).sum()) for k, name in SOURCE_NAMES.items()},
        }

        def record(group, values):
            metrics[group] = {name: _summary(errors) for name, errors in values.items()}
            for name, errors in values.items():
                aggregate.setdefault(group, {}).setdefault(name, []).append(errors)

        record("existing_stable_points", {name: _errors(z, reference, paired, ray_distance) for name, z in methods.items()})
        record("all_existing_with_future_reference", {
            name: _errors(z, reference, observed, ray_distance) for name, z in methods.items()
        })
        record("natural_holes", {
            "temporal": _errors(result.temporal_baseline, reference, missing, ray_distance),
            "reconstruction": _errors(result.depth, reference, missing, ray_distance),
            "geometric_only": _errors(result.depth, reference, missing & (result.source == 5), ray_distance),
        })
        metrics["natural_holes"]["reconstruction"]["filled"] = int(recovered.sum())
        metrics["natural_holes"]["temporal"]["filled"] = int((~observed & np.isfinite(result.temporal_baseline)).sum())
        if number in trial_indices:
            erased = _erase_blocks(raw, reference, result.fill_protected, rng)
            masked = np.where(erased, np.nan, raw)
            trial = reconstruct(masked, past, static, camera.rays, camera.focal, protect=guards[i], color=lab)
            record("masked_blocks", {
                "temporal": _errors(trial.temporal_baseline, reference, erased, ray_distance),
                "reconstruction": _errors(trial.depth, reference, erased, ray_distance),
            })
            metrics["withheld_pixels"] = int(erased.sum())
            # Temporal consensus acts independently on each ray. Clearing the
            # masked consensus before fitting is equivalent to hiding those rays
            # in every background input, without recomputing other rays.
            blind_z = np.where(erased, np.nan, static.depth)
            blind_static = StaticScene(blind_z, fit_surface(blind_z, camera.rays, camera.focal))
            blind_past = np.where(erased[None], np.nan, past)
            blind_color = cv2.cvtColor(camera.native_rgb(i, masked), cv2.COLOR_RGB2LAB).astype(np.float32)
            persistent = reconstruct(masked, blind_past, blind_static, camera.rays, camera.focal,
                                     protect=guards[i], color=blind_color)
            record("persistent_masked_blocks", {
                "temporal": _errors(persistent.temporal_baseline, reference, erased, ray_distance),
                "reconstruction": _errors(persistent.depth, reference, erased, ray_distance),
            })
            if np.any(np.isfinite(persistent.temporal_baseline[erased])):
                raise RuntimeError("Masked depth leaked into the temporal baseline")
        rows.append(metrics)
        original.append(raw)
        dense.append(result.depth)
        provenance.append(result.source)
        baseline.append(result.temporal_baseline)
        if i == preview:
            rgb_out = camera.native_rgb(i, result.depth)
            _ply(output / f"capture-{i:06d}-raw.ply", camera.world(raw), rgb)
            _ply(output / f"capture-{i:06d}-reconstructed.ply", camera.world(result.depth), rgb_out)
            _figure(output / "comparison.png", rgb_out, raw, result.depth, result.source, camera.times[i])
        p95 = metrics["existing_stable_points"]
        before, after = p95["raw"]["p95_mm"], p95["reconstruction"]["p95_mm"]
        comparison = f"paired 3D P95 {before:.3f} → {after:.3f} mm" if before is not None else "no stable pairs"
        print(f"{i:06d} {camera.times[i]:.3f} s  {int(recovered.sum()):,} recovered  {comparison}", flush=True)

    stacked = np.stack(dense)
    np.savez_compressed(
        output / "reconstructed-cam0.npz", episode=camera.episode.name, camera=CAMERA,
        calibration_profile=camera.profile_id, capture_index=np.array(captures, dtype=np.int32),
        time_s=camera.times[captures], depth_z_m=stacked, raw_depth_z_m=np.stack(original),
        temporal_baseline_z_m=np.stack(baseline), xyz_ur_base_m=camera.world(stacked), source=np.stack(provenance),
        native_intrinsics=camera.K, T_ur_base_native_depth=camera.base_from_depth,
    )
    combined = {group: {name: _summary(np.concatenate(chunks)) for name, chunks in methods.items()}
                for group, methods in aggregate.items()}
    combined["natural_holes"]["reference_visible"] = sum(row["reference_visible_holes"] for row in rows)
    for name in ("temporal", "reconstruction"):
        combined["natural_holes"][name]["filled"] = sum(row["natural_holes"][name]["filled"] for row in rows)
    combined["masked_blocks"]["withheld_pixels"] = sum(row.get("withheld_pixels", 0) for row in rows)
    combined["persistent_masked_blocks"]["withheld_pixels"] = combined["masked_blocks"]["withheld_pixels"]
    report = {
        "episode": camera.episode.name, "calibration_profile": camera.profile_id, "camera": CAMERA,
        "calibration_inputs": camera.files, "native_depth_hw": list(camera.shape), "range_m": list(camera.limits),
        "tcp_flange_mm": args.tcp_flange_mm, "contact_guard_radius_mm": 45,
        "background_capture_groups": groups, "past_offsets": list(HISTORY), "holdout_offsets": list(HOLDOUT),
        "preview_capture": preview, "source_codes": SOURCE_NAMES,
        "stable_background_rays": int(np.isfinite(static.depth).sum()),
        "fitted_background_surfels": int(np.isfinite(static.surface.depth).sum()),
        "evaluation": {
            "metric": "Euclidean UR Base XYZ distance on paired native rays, in mm",
            "reference": "median of held-out later captures with >=4 measurements and <=2 mm optical-Z spread",
            "existing_stable_points": "current measurement within 5 mm optical Z of the independent reference",
            "masked_blocks": "deterministic 5x5, 7x7, and 11x11 current-frame blocks on observed stable surfaces",
            "persistent_masked_blocks": "same blocks excluded from current, short history and static surfel training",
            "temporal_baseline": "same past-depth consensus and visibility gate, with 3D fitting and raycasting disabled",
        },
        "aggregate": combined, "frames": rows,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path, help="installation profile directory")
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--captures", nargs="+", type=int, help="camera capture IDs after the background intervals")
    parser.add_argument("--preview-capture", type=int)
    parser.add_argument("--background-window", nargs=2, action="append", type=float, metavar=("START_S", "END_S"))
    parser.add_argument("--tcp-flange-mm", nargs=3, type=float, default=[220., 0., 189.])
    parser.add_argument("--near", type=float, default=.065, help="near optical Z, in metres")
    parser.add_argument("--far", type=float, default=.55, help="far optical Z, in metres")
    args = parser.parse_args()
    if not np.isfinite([args.near, args.far, *args.tcp_flange_mm]).all() or not 0 < args.near < args.far:
        parser.error("Expected finite coordinates and 0 < near < far")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".oht-reconstruction-", dir=args.output.parent) as temporary:
        output = Path(temporary) / "result"
        output.mkdir()
        run(args, output)
        if args.output.exists():
            raise FileExistsError(args.output)
        output.rename(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
