"""Recompute section 5 of the OCRR report and compare with the frozen CSVs.

python tools/reproduce_ocrr_report.py DATASETS OUTPUT [--fetch]
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import PIL
import scipy
import ocrr_cranfield_figures as figures
import ocrr_cranfield_probe as probe
import ocrr_plate_dropout as dropout_probe
from ocrr_cranfield_figures import LABELS, METHODS
from ocrr_cranfield_probe import PLATE

TOOLS = Path(__file__).resolve().parent
REPORT = TOOLS.parent / "docs/research/cad-shape-prior-report.html"
COMMIT = "e0135119ba02f381637117ccc5dc509d61c8ab62"
ORIGIN = f"https://raw.githubusercontent.com/Menthy-Denayer/PCR_CAD_Model_Alignment_Comparison/{COMMIT}/datasets/"
SHA = "a737acf3b411bed2f99b8e44735bc3cd4e78155b19ff2a028ac0eb28592c0fd5"
COUNTS = dict(zip(LABELS, (5, 6, 8, 4, 3, 4, 7, 6, 7), strict=True))
LEVELS = ("original", "edge", "half", "across")


def check_inputs(root, fetch):
    paths = []
    for name, count in COUNTS.items():
        paths.append(f"CAD/{name}.stl")
        for i in range(1, count + 1):
            paths += [f"ground_truth/filtered/{name}_{i}.json",
                      f"point_clouds/filtered/{name}_{i}_Source.ply"]
    digest = hashlib.sha256()
    for rel in sorted(paths):
        path = root / rel
        if not path.exists() and fetch:
            print("Fetching", rel, flush=True)
            with urlopen(ORIGIN + rel, timeout=60) as response:
                raw = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Use --fetch or supply the pinned datasets folder.")
        digest.update(rel.encode() + b"\n" + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != SHA:
        raise ValueError(f"Data checksum mismatch: {digest.hexdigest()}. Check the revision and line endings.")
    print("109 input files verified", flush=True)


def compare_rows(path, report, keys, expected):
    block = re.search(r'download="ocrr-[^"]*-' + path.name.replace(".", r"\.") +
                      r'"\s+href="data:text/csv;[^"]*?base64,([^"]+)"', report)
    if not block:
        raise ValueError(f"No reference in report for {path.name}")
    text = base64.b64decode(block[1], validate=True).decode("utf-8-sig")
    reference = list(csv.DictReader(io.StringIO(text)))
    with path.open(encoding="utf-8-sig", newline="") as f:
        actual = list(csv.DictReader(f))
    def index(rows):
        records = {tuple(row[k] for k in keys): row for row in rows}
        if len(records) != expected or len(rows) != expected:
            raise ValueError(f"{path.name}: unexpected number of rows or duplicate keys")
        return records
    a, b = index(actual), index(reference)
    if a.keys() != b.keys():
        raise ValueError(f"{path.name}: different trial identifiers")
    max_delta = 0.0
    for key, row in a.items():
        if row.keys() != b[key].keys():
            raise ValueError(f"{path.name}: CSV columns changed")
        for field, value in row.items():
            target = b[key][field]
            if value == target:
                continue
            if not value or not target or not field.endswith(("_mm", "_deg")):
                raise ValueError(f"{key} {field}: {value!r} vs {target!r}")
            delta = abs(float(value) - float(target))
            if not math.isfinite(delta) or delta > 1e-6:
                raise ValueError(f"{key} {field}: {value} vs {target}")
            max_delta = max(max_delta, delta)
    print(f"{path.name}: {expected} rows match, max numeric difference {max_delta:g}")
    return actual, {"rows": expected, "max_abs_delta": max_delta, "exact": a == b}


def frame_medians(rows, field):
    scans = sorted({r["scan"] for r in rows})
    return np.array([np.median([float(r[field]) for r in rows if r["scan"] == s]) for s in scans])


def summaries(paired, scans, dropout):
    result = {"centroid_mm": {}, "visibility": {}, "plate": {}, "dropout": {}}
    for method in ("initial", "B0", "equal_count", "B1", "reverse_B0", "reverse_B1"):
        rows = [r for r in paired if r["method"] == method and r["added_sigma_mm"] == "0"]
        v = frame_medians(rows, "centroid_mm")
        result["centroid_mm"][method] = dict(median=float(np.median(v)),
                                            p95=float(np.percentile(v, 95)))
    for field in ("gain_mm", "reverse_gain_mm"):
        v = np.array([float(r[field]) for r in scans])
        by_model = np.array([r["model"] for r in scans])
        loo = [float(np.median(v[by_model != name])) for name in LABELS]
        result["visibility"][field] = dict(
            wins=int(sum(v > 0)), median=float(np.median(v)), leave_one_out=[min(loo), max(loo)],
            model_median=float(np.median([np.median(v[by_model == name]) for name in LABELS])))
    for method in ("initial", "A1", "equal_count", *METHODS):
        metrics = {}
        for field in ("hole_lateral_mm", "axis_deg", "noise_shift_mm", "noise_tilt_deg"):
            noise = field.startswith("noise")
            if noise and method == "initial":
                continue
            rows = [r for r in paired if r["method"] == method and r["scan"].startswith(PLATE+"_")
                    and r["added_sigma_mm"] == ("2" if noise else "0")]
            metrics[field] = float(np.median(frame_medians(rows, field)))
        result["plate"][method] = metrics
    for level in LEVELS:
        results = {}
        subset = [r for r in dropout if r["level"] == level]
        def key(r):
            return r["scan"], r["trial"], r["side"]
        common = {key(r) for r in subset if r["method"] == "A1" and r["returned"] == "1"}
        for method in ("initial", "A1", *METHODS):
            rows = [r for r in subset if r["method"] == method]
            valid = [r for r in rows if r["returned"] == "1"]
            shared = [r for r in valid if key(r) in common]
            def lateral(items):
                return float(np.median(frame_medians(items, "hole_lateral_mm"))) if items else None
            results[method] = dict(returned=len(valid), total=len(rows),
                                   lateral_mm=lateral(valid), shared_with_A1_mm=lateral(shared))
        result["dropout"][level] = results
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing inputs from the pinned public revision")
    parser.add_argument("--check-existing", action="store_true", help="Only redraw and verify existing paired/dropout CSVs")
    args = parser.parse_args()
    check_inputs(args.datasets, args.fetch)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    # Keep only one NumPy/SciPy runtime in memory and publish verified runs only.
    with TemporaryDirectory(dir=out, prefix="ocrr-") as staging:
        work = Path(staging)
        raw = out if args.check_existing else work
        if not args.check_existing:
            for task, target in ((probe, "paired.csv"), (dropout_probe, "dropout.csv")):
                print("Running", task.__name__, flush=True)
                with (work / target).open("w", encoding="utf-8", newline="") as f:
                    task.main([str(args.datasets)], stream=f)
        verify(args, raw, work)
        for path in sorted(work.iterdir(), key=lambda p: p.name == "summary.json"):
            path.replace(out / path.name)
    print("Verified. See", out / "summary.json")


def verify(args, raw, out):
    figures.main([str(args.datasets), str(raw / "paired.csv"), str(out),
                  "--dropout", str(raw / "dropout.csv")])
    # Reference CSVs are read only after the independent computations.
    report = REPORT.read_text(encoding="utf-8")
    paired, a = compare_rows(raw / "paired.csv", report, ["scan", "trial", "method", "added_sigma_mm"], 2040)
    scans, b = compare_rows(out / "scans.csv", report, ["scan"], 50)
    dropout, c = compare_rows(raw / "dropout.csv", report, ["scan", "trial", "method", "level", "side"], 1260)
    summary = summaries(paired, scans, dropout)
    summary.update(revision=COMMIT, inputs_sha256=SHA, check_existing=args.check_existing,
                   compared={"paired": a, "scans": b, "dropout": c},
                   versions=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, pillow=PIL.__version__))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
