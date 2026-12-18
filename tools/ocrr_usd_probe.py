"""Run the OCRR report estimators on one known rigid USD part and one OHT camera.

Offline diagnostic only. Uses a reference pose to construct the initial offsets.
Use --help for the input contract. The public-data example needs no Isaac Sim.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom

import ocrr_cranfield_probe as probe
import ocrr_plate_dropout as drop


def rigid(matrix, label):
    a = np.asarray(matrix, dtype=float)
    if (a.shape != (4, 4) or not np.isfinite(a).all()
            or not np.allclose(a[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1.0, atol=1e-5)):
        raise ValueError(f"{label} must be a rigid 4x4 transform. Bake scale into child meshes.")
    return a


def part_mesh(scene, path, time):
    stage = Usd.Stage.Open(str(scene.resolve()))
    if not UsdGeom.StageHasAuthoredMetersPerUnit(stage):
        raise ValueError("Explicitly set the USD stage metersPerUnit before evaluation")
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid USD length scale")
    root = stage.GetPrimAtPath(path)
    if not root or root.IsPseudoRoot():
        raise ValueError(f"Select a single rigid part, got {path}")
    cache = UsdGeom.XformCache(time)
    # USD uses row-vector matrices. The rest of this adapter uses columns.
    world = rigid(np.array(cache.GetLocalToWorldTransform(root)).T, path)
    triangles = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        obj = UsdGeom.Imageable(prim)
        if obj.ComputePurpose() not in ("default", "render") or obj.ComputeVisibility(time) == "invisible":
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f"Convert visible primitive {prim.GetPath()} to a triangle mesh")
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(time))
        if (mesh.GetSubdivisionSchemeAttr().Get() != "none" or np.any(counts != 3)
                or mesh.GetHoleIndicesAttr().Get(time)):
            raise ValueError(f"Triangulate and bake {prim.GetPath()} with subdivisionScheme=none")
        vertices = np.asarray(mesh.GetPointsAttr().Get(time), dtype=float)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(time))
        if (not np.isfinite(vertices).all() or indices.size != 3*counts.size
                or np.any(indices < 0) or np.any(indices >= len(vertices))):
            raise ValueError(f"Invalid USD mesh {prim.GetPath()}")
        local = np.linalg.inv(world) @ np.array(cache.GetLocalToWorldTransform(prim)).T
        points = vertices @ local[:3, :3].T + local[:3, 3]
        triangles.append(points[indices.reshape(-1, 3)] * (1000*scale))
    if not triangles:
        raise ValueError(f"No visible triangle meshes in {path}")
    world[:3, 3] *= scale
    return np.concatenate(triangles), world


def load_camera(path, camera, mask):
    with np.load(path, allow_pickle=False) as f:
        xyz = np.asarray(f[camera+"_point_cloud"], dtype=float)
        pose = rigid(f[camera+"_camera_extrinsics"], "optical to world")
    if xyz.ndim != 3 or xyz.shape[0] != 3:
        raise ValueError("Expected [3,H,W] world XYZ in metres")
    keep = np.isfinite(xyz).all(0)
    if mask:
        region = np.load(mask, allow_pickle=False)
        if region.shape != keep.shape or region.dtype != np.bool_:
            raise ValueError("The part mask must be a bool [H,W] .npy from the same view")
        keep &= region
    camera_from_world = np.diag([1., -1., -1., 1.]) @ np.linalg.inv(pose)
    scan = xyz[:, keep].T @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    if len(scan) < 12 or np.any(scan[:, 2] >= 0):
        raise ValueError("Need at least 12 finite foreground points, all in front of the camera")
    return scan*1000, camera_from_world


def example(dataset, output):
    """Repackage one public scan. This does not simulate a new observation."""
    name = probe.PLATE + "_1"
    meta = json.loads((dataset/"ground_truth"/"filtered"/f"{name}.json").read_text())
    stl = dataset/"CAD"/f"{probe.PLATE}.stl"
    dtype = [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("tag", "<u2")]
    faces = np.fromfile(stl, dtype=dtype, offset=84)["v"]
    _, center = probe.sample_model(stl, meta["scale"], np.random.default_rng(0))
    transform = np.asarray(meta["transformation"][0])
    transform[:3, 3] -= transform[:3, :3] @ center / 1000
    world_from_camera = np.array([[0., -1., 0., .4], [1., 0., 0., -.2],
                                  [0., 0., 1., .6], [0., 0., 0., 1.]])
    world_from_object = world_from_camera @ transform
    world_from_object[:3, 3] *= meta["scale"]
    output.mkdir(exist_ok=True, parents=True)
    stage = Usd.Stage.CreateNew(str((output/"plate.usda").resolve()))
    UsdGeom.SetStageMetersPerUnit(stage, 1/meta["scale"])
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Plate")
    root.AddTransformOp().Set(Gf.Matrix4d(world_from_object.T.tolist()))
    mesh = UsdGeom.Mesh.Define(stage, "/Plate/Visual")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(faces.reshape(-1, 3).tolist())
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(list(range(3*len(faces))))
    stage.GetRootLayer().Save()
    raw = probe.read_scan(dataset/"point_clouds"/"filtered"/f"{name}_Source.ply") / 1000
    world = raw @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    np.savez(output/f"{name}.npz", demo_point_cloud=world.T[:, None, :],
             demo_camera_extrinsics=world_from_camera @ np.diag([1., -1., -1., 1.]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("example", help="Create a public-data USD round-trip fixture")
    demo.add_argument("datasets", type=Path)
    demo.add_argument("output", type=Path)
    run = commands.add_parser("run", help="Evaluate a single synchronized camera/part frame")
    run.add_argument("scene", type=Path)
    run.add_argument("prim", help="Rigid part root with visible triangulated mesh descendants")
    run.add_argument("observation", type=Path, help="OHT observation NPZ, positions in world metres")
    run.add_argument("camera")
    run.add_argument("output", type=Path, help="Per-frame output directory")
    roi = run.add_mutually_exclusive_group(required=True)
    roi.add_argument("--mask", type=Path, help="Bool HxW .npy for the selected camera and part")
    roi.add_argument("--isolated", action="store_true", help="Input contains only this part")
    reference = run.add_mutually_exclusive_group(required=True)
    reference.add_argument("--stage-reference", action="store_true", help="Stage pose matches this exact frame")
    reference.add_argument("--world-from-object", type=Path, help="Synchronized 4x4 .npy, part to world, metres")
    run.add_argument("--time", type=float, help="USD time code, defaults to the authored default")
    run.add_argument("--index", type=int, default=0, help="Seed index for this frame")
    run.add_argument("--center-mm", type=float, nargs=3, help="Hole center in prim axes, mm")
    run.add_argument("--axis", type=float, nargs=3, help="Hole direction in prim axes")
    run.add_argument("--cut-x", type=float, nargs=3, help="Tangent for the optional fixed 90 mm dropout test")
    args = parser.parse_args()
    if args.command == "example":
        return example(args.datasets, args.output)
    if (args.center_mm is None) != (args.axis is None) or (args.cut_x and not args.axis):
        parser.error("Provide both --center-mm and --axis for the circular-opening test")
    time = Usd.TimeCode.Default() if args.time is None else Usd.TimeCode(args.time)
    faces, world = part_mesh(args.scene, args.prim, time)
    if args.world_from_object:
        world = rigid(np.load(args.world_from_object, allow_pickle=False), "part to world")
    scan, camera = load_camera(args.observation, args.camera, args.mask)
    transform = camera @ world
    model = probe.sample_triangles(faces, np.random.default_rng([probe.SEED, 0, 0]))
    rotation = transform[:3, :3]
    ref = rotation, transform[:3, 3]*1000 + rotation @ model[1]
    opening_at = None
    if args.axis:
        axis = np.array(args.axis)
        if not np.isfinite(axis).all() or not np.isfinite(args.center_mm).all() or not np.linalg.norm(axis):
            parser.error("Need finite hole geometry and a nonzero axis")
        axis /= np.linalg.norm(axis)

        def opening_at(pose, center):
            r, t = pose
            return r @ (args.center_mm - center) + t, r @ axis

    if args.cut_x:
        x = np.array(args.cut_x)
        if not np.isfinite(x).all() or not np.linalg.norm(x) or abs(x @ axis) > 1e-6*np.linalg.norm(x):
            parser.error("--cut-x must be nonzero and perpendicular to --axis")
        x /= np.linalg.norm(x)
        basis = np.column_stack([x, axis, np.cross(x, axis)])
    args.output.mkdir(exist_ok=True, parents=True)
    name = args.observation.stem
    rows = probe.evaluate_points(name, scan, model, ref, [probe.SEED, args.index, 1], opening_at)
    with (args.output/"paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(probe.FIELDS)
        writer.writerows(rows)
    if args.cut_x:
        with (args.output/"dropout.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(drop.FIELDS)
            writer.writerows(drop.dropout_rows(name, args.index, scan, ref, *model, opening_at, basis))
    print(f"{args.prim}: {len(faces)} triangles, {len(scan)} scan points, output {args.output}")


if __name__ == "__main__":
    main()
