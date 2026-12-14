"""Build causal, full-resolution static CAM0 snapshots for an OHT comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.OHT.data.static_accumulation import observation_block, repeatable_background, spatially_supported
from finetune.OHT.data.rgbd_coverage import recover_static, surface_links
from tools.extend_oht_rgbd_coverage import STATIC_OFFSETS
from tools.reconstruct_oht_rgbd import EpisodeCamera, HOLDOUT, _errors, _reference, _summary


def read_z16(camera, index):
    file = camera.directory / camera.frames[index]["depth_file"]
    data = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if data is None or data.shape != camera.shape or data.dtype != np.uint16:
        raise ValueError(f"Unexpected native depth format at {file}")
    return data


def _remove_near_tool(raw, center, camera, radius=.060):
    if not np.isfinite(center).all():
        raw.fill(0)
        return
    x, y, z = center
    if z + radius < camera.limits[0] or z - radius > camera.limits[1]:
        return
    height, width = raw.shape
    near = max(camera.limits[0], z - radius)
    far = z + radius
    corners = [[(q + sign * radius) / distance for sign in (-1, 1) for distance in (near, far)]
               for q in (x, y)]
    imin = np.floor(np.min(corners, axis=1) * camera.K.diagonal()[:2] + camera.K[:2, 2]).astype(int)
    imax = np.ceil(np.max(corners, axis=1) * camera.K.diagonal()[:2] + camera.K[:2, 2]).astype(int) + 1
    u0, v0 = np.maximum(0, imin)
    u1, v1 = np.minimum([width, height], imax)
    if u0 >= u1 or v0 >= v1:
        return
    region = np.s_[v0:v1, u0:u1]
    z_roi = raw[region].astype(np.float32) * camera.scale
    delta = camera.rays[region] * z_roi[..., None] - center.astype(np.float32)
    inside = np.einsum("hwi,hwi->hw", delta, delta) <= radius**2
    raw[region][inside] = 0


def _tool_positions(camera, last, tcp_flange_mm):
    robot_time, _, _ = camera.robot_trajectory
    indices = np.arange(last + 1)
    available = indices[(camera.times[indices] >= robot_time[0]) & (camera.times[indices] <= robot_time[-1])]
    transform = camera.base_from_logged_tcp(available)
    world = transform[:, :3, 3] + transform[:, :3, :3] @ camera.logged_tcp_relative_point(tcp_flange_mm)
    optical = np.full((len(indices), 3), np.nan)
    optical[available] = (world - camera.base_from_depth[:3, 3]) @ camera.base_from_depth[:3, :3]
    return optical


def _paint_added(color, depth, added, modes, ranges, read_block, tool, camera):
    pending = np.flatnonzero(added)
    if not len(pending):
        return 0
    color[added] = [148, 156, 168]
    painted = 0
    examined = np.zeros(len(modes), dtype=bool)
    for _ in range(min(len(modes), 24)):
        expected = depth.ravel()[pending]
        supported = np.abs(modes.reshape(len(modes), -1)[:, pending] - expected) <= .0020
        support = np.where(examined, 0, supported.sum(axis=1))
        choice = int(np.argmax(support))
        if support[choice] == 0:
            break
        examined[choice] = True
        first, stop = ranges[choice]
        raw = read_block(first, stop)
        for j, frame in enumerate(raw):
            _remove_near_tool(frame, tool[first + j], camera)
        match = np.abs(raw.reshape(len(raw), -1)[:, pending] * camera.scale - expected) <= .0020
        covered = np.zeros(len(pending), dtype=bool)
        for _ in range(min(12, len(raw))):
            witness = int(np.argmax(match.sum(axis=1)))
            take = match[witness]
            if not take.any():
                break
            capture = first + witness
            actual = raw[witness].astype(np.float32) * camera.scale
            actual[actual == 0] = np.nan
            rgb = camera.native_rgb(capture, actual)
            pixels = pending[take]
            color.reshape(-1, 3)[pixels] = rgb.reshape(-1, 3)[pixels]
            covered |= take
            match[:, take] = False
        pending = pending[~covered]
        painted += int(covered.sum())
        if not len(pending):
            break
    return painted


def run(coverage, target, cache_path=None):
    cv2.setNumThreads(1)
    report = json.loads((coverage / "coverage-metrics.json").read_text())
    files = report["calibration_inputs"]
    for item in files.values():
        if sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Calibration inputs changed since the existing reconstruction")
    episode = Path(files["native_depth"]["path"]).parents[2]
    profile = Path(files["profile_session"]["path"]).parent
    camera = EpisodeCamera(episode, profile, *report["range_m"])
    with np.load(coverage / "coverage-extension.npz", allow_pickle=False) as archive:
        captures = archive["capture_index"].tolist()
        previous = archive["static_depth_z_m"]
        previous_rgb = archive["static_rgb"]
        prior_extension = archive["added_depth_z_m"]
    history_captures = [index for group in report["historic_capture_groups"] for index in group]
    baseline = Path(report["baseline_directory"])
    baseline_report = json.loads((baseline / "metrics.json").read_text())
    with np.load(baseline / "reconstructed-cam0.npz", allow_pickle=False) as original:
        np.testing.assert_array_equal(original["capture_index"], captures)
        earlier_reconstruction = original["depth_z_m"]
    history_captures.extend(index for group in baseline_report["background_capture_groups"] for index in group)
    if max(history_captures) >= captures[0]:
        raise ValueError("The existing static surface must precede the comparison")

    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False) if cache_path else None
    if cache is not None:
        if cache.shape != (len(camera.frames), *camera.shape) or cache.dtype != np.uint16:
            raise ValueError("The depth cache must match the episode's native Z16 camera frames")
        for index in (0, captures[0], captures[-1], len(cache) - 1):
            np.testing.assert_array_equal(cache[index], read_z16(camera, index))

    tool = _tool_positions(camera, captures[-1], baseline_report["tcp_flange_mm"])
    guards = camera.contact_guards(captures, baseline_report["tcp_flange_mm"])
    rgb = previous_rgb.copy()
    state = previous.copy()
    anchors = previous.copy()
    evidence = np.where(np.isfinite(previous), 24, 0).astype(np.float32)
    sum_z = np.nan_to_num(previous) * evidence
    farther_count = np.zeros(camera.shape, dtype=np.uint16)
    first_farther = np.full(camera.shape, np.inf, dtype=np.float32)
    last_farther = np.full(camera.shape, -np.inf, dtype=np.float32)
    observed = np.zeros(camera.shape, dtype=bool)
    start = 0
    modes, weights, ends, ranges = [], [], [], []
    rows, depths, colors, marks, audits, live_additions, live_audits = [], [], [], [], [], [], []
    fixed = np.isfinite(previous)
    direction = np.linalg.norm(camera.rays, axis=2)

    with ThreadPoolExecutor(max_workers=6) as readers:
        def read_block(first, stop):
            if cache is not None:
                return np.array(cache[first:stop])
            return np.stack(list(readers.map(lambda i: read_z16(camera, i), range(first, stop))))

        for index, capture in enumerate(captures):
            stop = capture + 1
            partitions = np.linspace(start, stop, (stop - start + 47) // 48 + 1, dtype=int)
            for first, end in zip(partitions[:-1], partitions[1:]):
                raw = read_block(first, end)
                nearest, farthest = report["range_m"]
                bounds = raw.astype(np.float32) * camera.scale
                observed |= ((bounds >= nearest) & (bounds <= farthest)).any(axis=0)
                for j, frame in enumerate(raw):
                    _remove_near_tool(frame, tool[first + j], camera)
                depth, count = observation_block(raw, camera.scale, camera.limits)
                modes.append(depth)
                weights.append(count)
                end_time = float(camera.times[end - 1])
                ends.append(end_time)
                ranges.append((first, end))

                agrees = np.abs(depth - anchors) <= .0022
                update = np.where(agrees, count, 0).astype(np.float32)
                evidence += update
                sum_z += np.nan_to_num(depth) * update
                state = np.divide(sum_z, evidence, out=np.full_like(state, np.nan), where=evidence > 0)
                farther = depth > anchors + .0055
                farther_count += farther
                np.minimum(first_farther, end_time, out=first_farther, where=farther)
                last_farther[farther] = end_time

            mode_stack = np.stack(modes)
            undiscovered = np.isnan(state)
            contradicted = (farther_count >= 3) & (last_farther - first_farther >= 6.)
            proposal, witnesses = repeatable_background(mode_stack, np.stack(weights), ends, undiscovered | contradicted)
            proposal[~undiscovered & ~(proposal > anchors + .0055)] = np.nan
            accepted = spatially_supported(state, proposal, camera.rays)
            added = accepted & undiscovered
            revised = accepted & ~undiscovered
            anchors[accepted] = proposal[accepted]
            state[accepted] = proposal[accepted]
            evidence[accepted] = witnesses[accepted]
            sum_z[accepted] = state[accepted] * evidence[accepted]
            farther_count[accepted] = 0
            first_farther[accepted], last_farther[accepted] = np.inf, -np.inf
            n_painted = _paint_added(rgb, state, accepted, mode_stack, ranges, read_block, tool, camera)

            later = _reference(np.stack([camera.depth(capture + offset) for offset in HOLDOUT]))
            expanded = np.isfinite(state) & ~fixed
            visible = expanded & np.isfinite(later)
            occluded = visible & (later < state - .005)
            audit = _errors(state, later, visible & ~occluded, direction)
            audits.append(audit)

            measured = camera.original_depth(capture)
            completed = np.where(np.isfinite(prior_extension[index]), prior_extension[index], earlier_reconstruction[index])
            missing = np.isnan(measured) & np.isnan(completed) & expanded
            appearance = cv2.cvtColor(camera.native_rgb(capture, np.where(np.isfinite(measured), measured, state)), cv2.COLOR_RGB2LAB)
            background_color = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            appearance_agrees = np.linalg.norm(appearance.astype(np.float32) - background_color, axis=2) <= 17.
            past = np.stack([camera.depth(capture - offset) for offset in STATIC_OFFSETS])
            extra = recover_static(camera.depth(capture), missing, past, state, surface_links(state, camera.rays),
                                   tool=guards[capture], appearance_agrees=appearance_agrees)
            visible_added = np.isfinite(extra)
            if np.any(visible_added & ~missing):
                raise ValueError("A static addition would overwrite a current or reconstructed point")
            live_additions.append(extra)
            live_audit = _errors(extra, later, visible_added, direction)
            live_audits.append(live_audit)
            row = {
                "capture": capture, "time_s": float(camera.times[capture]), "frames_read": stop,
                "fused_pose_available_frames": int(np.isfinite(tool[:stop, 2]).sum()),
                "static_points": int(np.isfinite(state).sum()), "confirmed_since_previous": int(added.sum()),
                "confirmed_since_fixed": int(expanded.sum()), "revised_surface": int(revised.sum()),
                "accepted_with_rgb": n_painted, "visible_added_to_reconstruction": int(visible_added.sum()),
                "observed_in_workcell_range": int(observed.sum()),
                "reference_occluded": int(occluded.sum()), "later_visible_audit": _summary(audit),
                "reconstruction_fill_audit": _summary(live_audit),
            }
            rows.append(row)
            depths.append(state.copy())
            colors.append(rgb.copy())
            marks.append(expanded)
            print(f"{capture:06d} · {row['static_points']:,} static · +{row['confirmed_since_previous']:,} confirmed"
                  f" · {row['revised_surface']:,} revised · +{row['visible_added_to_reconstruction']:,} visible", flush=True)
            start = stop

    np.savez_compressed(target / "static-snapshots.npz", capture_index=np.array(captures, dtype=np.int32),
                        depth_z_m=np.stack(depths), rgb=np.stack(colors), added=np.stack(marks),
                        live_added_depth_z_m=np.stack(live_additions),
                        native_intrinsics=camera.K, T_ur_base_native_depth=camera.base_from_depth)
    audit = np.concatenate(audits)
    live_audit = np.concatenate(live_audits)
    summary = {
        "episode": episode.name, "camera": camera.directory.name, "calibration_profile": camera.profile_id,
        "coverage_directory": str(coverage), "range_m": report["range_m"], "calibration_inputs": files,
        "fixed_static_points": int(fixed.sum()), "frames": rows,
        "final_unobserved_rays_in_workcell_range": int((~observed).sum()),
        "final_observed_but_unconfirmed_rays": int((observed & np.isnan(state)).sum()),
        "later_visible_audit": {**_summary(audit), "over_5_mm": int((audit > 5).sum())},
        "reconstruction_fill_audit": {**_summary(live_audit), "over_5_mm": int((live_audit > 5).sum())},
        "audit_offsets": list(HOLDOUT), "minimum_evidence_span_s": 12,
    }
    (target / "static-accumulation-metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True, help="the earlier coverage extension output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-z16", type=Path, help="optional local N×480×640 cache of the episode's raw Z16")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".oht-static-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        run(args.coverage.resolve(strict=True), stage, args.native_z16)
        if args.output.exists():
            raise FileExistsError(args.output)
        stage.rename(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
