"""Restore visible fixed-shaft samples from an existing CAM0 static accumulation."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.OHT.data.shaft_composite import SHAFT_SOURCE, composite_shaft, shaft_surface
from tools.reconstruct_oht_rgbd import EpisodeCamera, HOLDOUT, _errors, _reference, _summary


def _read_report(path):
    return json.loads(path.read_text())


def _checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _complete_depths(static_directory, report):
    coverage = Path(report["coverage_directory"])
    coverage_report = _read_report(coverage / "coverage-metrics.json")
    with np.load(Path(coverage_report["baseline_directory"]) / "reconstructed-cam0.npz", allow_pickle=False) as prior:
        captures = prior["capture_index"]
        depths = prior["depth_z_m"]
    with np.load(coverage / "coverage-extension.npz", allow_pickle=False) as extra:
        np.testing.assert_array_equal(extra["capture_index"], captures)
        coverage_added = extra["added_depth_z_m"]
        depths = np.where(np.isfinite(coverage_added), coverage_added, depths)
    with np.load(static_directory / "static-snapshots.npz", allow_pickle=False) as scene:
        np.testing.assert_array_equal(scene["capture_index"], captures)
        visible = scene["live_added_depth_z_m"]
        depths = np.where(np.isfinite(visible), visible, depths)
        return captures, depths, scene["depth_z_m"], scene["rgb"], scene["T_ur_base_native_depth"]


def run(static_directory, shaft_report, output, preview_capture):
    cv2.setNumThreads(1)
    report = _read_report(static_directory / "static-accumulation-metrics.json")
    fit = _read_report(shaft_report)
    files = report["calibration_inputs"]
    for item in files.values():
        if sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("CAM0 calibration changed after the static map was built")
    episode = Path(files["native_depth"]["path"]).parents[2]
    calibration = Path(files["profile_session"]["path"]).parent
    camera = EpisodeCamera(episode, calibration, *report["range_m"])
    if fit["episode"] != episode.name or fit["calibration_profile"]["id"] != camera.profile_id:
        raise ValueError("The shaft fit must use the same episode and calibration profile")
    fitted_transform = np.asarray(fit["extrinsic_matrices"]["T_base_rgb_camera_0"]) @ camera.color_from_depth
    np.testing.assert_allclose(fitted_transform, camera.base_from_depth, atol=1e-8, rtol=0)
    shaft_fit = fit["viewer"]["geometry_overlays"]["shaft_axis"]
    if shaft_fit["coordinate_system"] != "UR Base, metres":
        raise ValueError("Expected a metric shaft fit in UR Base")
    center = np.asarray(shaft_fit["center_m"])
    direction = np.asarray(shaft_fit["direction"])
    extent = np.asarray(shaft_fit["fitted_extent"])
    radius = float(shaft_fit["radius_mm"]) * .001
    if (center.shape != (3,) or direction.shape != (3,) or extent.shape != (2, 3)
            or not np.isfinite(np.r_[center, direction, extent.ravel(), radius]).all()
            or not np.isclose(np.linalg.norm(direction), 1, atol=1e-6) or radius <= 0
            or (extent[1] - extent[0]) @ direction <= 0):
        raise ValueError("Invalid shaft geometry or tip-to-mount direction")

    captures, depths, atlas, rgb, transform = _complete_depths(static_directory, report)
    np.testing.assert_array_equal(transform, camera.base_from_depth)
    if preview_capture not in captures:
        raise ValueError("Preview capture must be in the existing comparison")
    ray_norm = np.linalg.norm(camera.rays, axis=2)
    rows, additions, sources, masks, audits = [], [], [], [], []
    for index, capture in enumerate(captures):
        i = int(capture)
        measured = camera.original_depth(i)
        before = np.where(np.isfinite(measured) & np.isnan(camera.depth(i)), measured, depths[index])
        static_depth = atlas[index]
        mask, along = shaft_surface(camera.world(static_depth), center, direction, extent, radius)
        appearance = camera.native_rgb(i, np.where(np.isfinite(measured), measured, static_depth))
        lab = cv2.cvtColor(appearance, cv2.COLOR_RGB2LAB).astype(np.float32)
        background_lab = cv2.cvtColor(rgb[index], cv2.COLOR_RGB2LAB)
        color_error = np.linalg.norm(lab - background_lab, axis=2)
        patch, foreground, shadow = composite_shaft(measured, before, static_depth, mask, along, color_error)
        use = np.isfinite(patch)
        if np.any(use & (np.isfinite(measured) | foreground | ~mask)):
            raise ValueError(f"The proposed shaft patch conflicts with current measurements in frame {i}")
        after = np.where(use, patch, before)
        baseline_on_shaft = mask & (np.abs(before - static_depth) <= .0035)
        restored_on_shaft = mask & (np.abs(after - static_depth) <= .0035)
        later = _reference(np.stack([camera.depth(i + offset) for offset in HOLDOUT]))
        audited = use & np.isfinite(later)
        errors = _errors(patch, later, audited, ray_norm)
        audits.append(errors)
        row = {
            "capture": i, "time_s": float(camera.times[i]), "atlas_shaft_points": int(mask.sum()),
            "before_on_shaft": int(baseline_on_shaft.sum()), "after_on_shaft": int(restored_on_shaft.sum()),
            "shaft_added": int((use & np.isnan(before)).sum()),
            "shaft_replaced_inferred": int((use & np.isfinite(before)).sum()),
            "foreground_on_shaft_rays": int(foreground.sum()), "occlusion_guarded_missing": int(shadow.sum()),
            "later_visible_audit": {**_summary(errors), "later_nearer_over_5_mm": int((audited & (later < patch - .005)).sum())},
        }
        rows.append(row)
        additions.append(patch)
        masks.append(mask)
        sources.append(np.where(use, SHAFT_SOURCE, 0).astype(np.uint8))
        print(f"{i} · {row['before_on_shaft']:,} → {row['after_on_shaft']:,} on shaft · "
              f"+{row['shaft_added']:,} added · {row['occlusion_guarded_missing']:,} guarded", flush=True)

    np.savez_compressed(output / "shaft-completion.npz", capture_index=captures,
                        added_depth_z_m=np.stack(additions), source=np.stack(sources), shaft_surface=np.stack(masks),
                        native_intrinsics=camera.K, T_ur_base_native_depth=camera.base_from_depth)
    summary = {
        "episode": episode.name, "calibration_profile": camera.profile_id, "camera": camera.directory.name,
        "static_directory": str(static_directory), "shaft_fit_report": str(shaft_report),
        "shaft_fit_report_sha256": _checksum(shaft_report), "shaft_fit": shaft_fit,
        "preview_capture": preview_capture, "source_code": SHAFT_SOURCE,
        "audit_offsets": list(HOLDOUT), "later_visible_audit": _summary(np.concatenate(audits)), "frames": rows,
    }
    (output / "shaft-completion-metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", type=Path, required=True, help="the accumulated static snapshots")
    parser.add_argument("--shaft-fit", type=Path, required=True, help="profile-verified calibration report with the shaft fit")
    parser.add_argument("--preview-capture", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".oht-shaft-", dir=args.output.parent) as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        run(args.static.resolve(strict=True), args.shaft_fit.resolve(strict=True), stage, args.preview_capture)
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
