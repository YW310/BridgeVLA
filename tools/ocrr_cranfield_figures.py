"""Build the detailed figures for the CAD prior report from the released scans.

Run with: python tools/ocrr_cranfield_figures.py DATASETS paired.csv OUTPUT_DIR
Requires the probe's dependencies plus Pillow. No fitting or ICP is repeated here.
"""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ocrr_cranfield_probe import PLATE, TRIALS, SEED, opening, read_scan, sample_model


LABELS = {
    PLATE: "底板 / 顶板", "Pendulum": "摆杆", "Separator": "隔板",
    "Shaft-New": "轴件", "Round-Peg": "圆销", "Square-Peg": "方销",
    "Bookshelf": "书架", "Guitar": "吉他", "Range_Hood": "抽油烟机",
}
METHODS = ("B0", "B1", "reverse_B0", "reverse_B1")
INK, MUTED, LINE = "#17364c", "#486074", "#d6e3e9"
BLUE, GREEN, RUST = "#1b6389", "#087365", "#ae4d1a"


class Figure:
    """Standalone, scalable figures. Keep the same typefaces as the report."""

    def __init__(self, height, label):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" '
            f'role="img" aria-label="{label}" font-family="Microsoft YaHei UI, Microsoft YaHei, sans-serif">',
            f'<title>{label}</title>',
        ]

    def text(self, x, y, s, size=15, color=INK, anchor="start", bold=False):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{650 if bold else 400}">{s}</text>')

    def rect(self, x, y, w, h, fill, radius=0):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
                          f'fill="{fill}" rx="{radius}"/>')

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash="none"):
        self.parts.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def mark(self, x, y, color, title, diamond=False):
        shape = (f'<path d="M{x:g} {y-6:g}l6 6-6 6-6-6z"' if diamond
                 else f'<circle cx="{x:g}" cy="{y:g}" r="4.1"')
        tag = "path" if diamond else "circle"
        self.parts.append(f'{shape} fill="{color}" stroke="#fff" stroke-width="0.8">'
                          f'<title>{title}</title></{tag}>')

    def image(self, x, y, img, width=300, height=115):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode()
        self.parts.append(f'<image x="{x}" y="{y}" width="{width}" height="{height}" '
                          f'href="data:image/png;base64,{encoded}"/>')

    def write(self, path):
        path.write_text("\n".join(self.parts + ["</svg>"]), encoding="utf-8")


def paired_view(stl, scale, transform, scan):
    """Orthographic CAD and scan thumbnails, sharing the reference pose and scale."""
    record = [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]
    faces = np.fromfile(stl, dtype=record, offset=84)["v"].astype(float) * (1000 / scale)
    a, b, c = faces.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    centroid = np.average(faces.mean(1), weights=areas, axis=0)
    faces = (faces - centroid) @ transform[:3, :3].T
    scan = scan - transform[:3, 3] * 1000
    cloud = np.vstack([faces.reshape(-1, 3), scan])
    offset = (cloud.max(0) + cloud.min(0)) / 2
    # Supersample and resolve depth per pixel. Larger Z is closer to this camera.
    width, height = 600, 460
    unit = min((width - 32) / np.ptp(cloud[:, 0]), (height - 26) / np.ptp(cloud[:, 1]))
    def project(points):
        return (points - offset) * [unit, -unit, unit] + [width/2, height/2, 0]

    zbuf = np.full((height, width), -np.inf)
    rgb = np.full((height, width, 3), 255, dtype=np.uint8)
    for tri in project(faces):
        p, q, r = tri
        u, v = q - p, r - p
        normal = np.cross(u, v)
        if abs(normal[2]) < 1e-8:
            continue
        xmin, ymin = np.floor(tri.min(0)[:2]).astype(int)
        xmax, ymax = np.ceil(tri.max(0)[:2]).astype(int)
        y, x = np.ogrid[ymin:ymax+1, xmin:xmax+1]
        alpha = ((x-p[0])*v[1] - (y-p[1])*v[0]) / normal[2]
        beta = ((y-p[1])*u[0] - (x-p[0])*u[1]) / normal[2]
        depth = p[2] + alpha*u[2] + beta*v[2]
        view = zbuf[ymin:ymax+1, xmin:xmax+1]
        keep = (alpha >= -1e-7) & (beta >= -1e-7) & (alpha+beta <= 1.0000001) & (depth > view)
        view[keep] = depth[keep]
        normal *= np.sign(normal[2]) / np.linalg.norm(normal)
        light = np.clip(normal @ [-.40, -.54, .74], 0, 1)
        rgb[ymin:ymax+1, xmin:xmax+1][keep] = np.array([28, 65, 94]) + light * np.array([97, 122, 125])
    image = Image.new("RGB", (2*width, height), "white")
    image.paste(Image.fromarray(rgb))
    draw = ImageDraw.Draw(image)
    radius = np.clip(85 / np.sqrt(len(scan)), 1.4, 2.5)
    for x, y, _ in project(scan):
        draw.ellipse((x+width-radius, y-radius, x+width+radius, y+radius), fill=GREEN)
    return image.resize((600, 230), Image.Resampling.LANCZOS)


def atlas(dataset, metadata, scans):
    fig = Figure(641, "九个 STL 与每个模型第一帧的实测点云，左右共用参考视角")
    for i, (name, label) in enumerate(LABELS.items()):
        x, y = (i % 3)*320 + 5, (i // 3)*213 + 3
        series = scans[name]
        first = series[0]
        meta = metadata[first]
        ply = read_scan(dataset / "point_clouds" / "filtered" / f"{first}_Source.ply")
        pair = paired_view(dataset / "CAD" / f"{name}.stl", meta["scale"],
                           np.array(meta["transformation"][0]), ply)
        fig.rect(x, y, 310, 202, "#ffffff", 5)
        fig.rect(x, y, 310, 33, "#e7f1f7" if i < 6 else "#e2f3ee", 4)
        fig.text(x+10, y+23, f"{i+1:02}   {label}", 17, INK, bold=True)
        fig.text(x+300, y+22, f"{len(series)} 帧", 15, MUTED, "end")
        fig.image(x+5, y+38, pair)
        fig.text(x+79, y+174, "CAD", 14, BLUE, "middle", True)
        fig.text(x+231, y+174, f"实扫 1 · {len(ply):,} 点", 14, GREEN, "middle")
        fig.text(x+155, y+195, name+".stl", 14, MUTED, "middle")
    return fig


def gain_plot(scans, values):
    fig = Figure(582, "每个扫描的质心偏差改善量，按模型与最近邻查询方向分组")
    fig.text(12, 26, "逐帧改善量（mm）", 18, INK, bold=True)
    fig.mark(321, 20, GREEN, "偏差减小")
    fig.text(333, 26, "偏差减小", 15, GREEN)
    fig.mark(431, 20, RUST, "偏差增大")
    fig.text(443, 26, "偏差增大", 15, RUST)
    fig.mark(544, 20, INK, "模型内中位数", True)
    fig.text(557, 26, "模型内中位数", 15)
    fig.text(946, 26, "两图横轴范围不同", 15, MUTED, "end")
    for i, (name, label) in enumerate(LABELS.items()):
        y = 103 + 48*i
        fig.rect(5, y-24, 945, 47, "#ffffff" if i % 2 == 0 else "#f2f6f9")
        fig.text(12, y+6, f"{i+1:02}  {label}", 15)
        if i == 6:
            fig.line(5, y-24, 950, y-24, "#9cb3c0", 1.5)
    for j, (title, lo, hi, ticks) in enumerate([
        ("CAD → 实测点", -2.5, 7.5, [-2, 0, 2, 4, 6]),
        ("实测点 → CAD", -1.2, 1.2, [-1, -.5, 0, .5, 1]),
    ]):
        start = 153 + j*414
        def at(x):
            return start + (x-lo)*327/(hi-lo)
        fig.text(start+164, 63, title, 17, INK, "middle", True)
        fig.text(start+367, 63, "改善帧", 14, MUTED, "middle")
        for tick in ticks:
            fig.line(at(tick), 79, at(tick), 511, "#738e9e" if tick == 0 else LINE, 1.5 if tick == 0 else 1)
            fig.text(at(tick), 536, f"{tick:g}", 14, MUTED, "middle")
        for i, series in enumerate(scans.values()):
            y = 103 + 48*i
            gains = [np.median(values[s, METHODS[j*2]]) - np.median(values[s, METHODS[j*2+1]]) for s in series]
            for s, gain, dy in zip(series, gains, np.linspace(-6, 18, len(series))):
                fig.mark(at(gain), y+dy, GREEN if gain > 0 else RUST, f"{s}  {gain:+.4f} mm")
            center = np.median(gains)
            fig.mark(at(center), y-16, INK, f"中位数 {center:+.4f} mm", True)
            fig.text(start+367, y+5, f"{sum(g > 0 for g in gains)}/{len(gains)}", 15, INK, "middle")
        fig.text(start+163, 568, "完整面偏差 − 可见面偏差（mm）", 15, MUTED, "middle")
    return fig


def cases(values):
    fig = Figure(327, "圆销第1帧和吉他第1帧对六组配对初值的响应")
    fig.mark(18, 18, BLUE, "完整面")
    fig.text(32, 24, "完整面 B0", 15, BLUE)
    fig.mark(158, 18, GREEN, "可见面", True)
    fig.text(172, 24, "可见面 B1", 15, GREEN)
    fig.line(300, 18, 334, 18, RUST, 1.5, "5 3")
    fig.text(342, 24, "初始平移偏差 5 mm", 15, RUST)
    fig.text(949, 24, "CAD → 实测点  ·  越靠左越好", 15, MUTED, "end")
    for j, (s, label) in enumerate([("Round-Peg_1", "圆销"), ("Guitar_1", "吉他")]):
        start = 78 + j*483
        fig.text(start, 61, f"{label}第 1 帧   /   {s}", 17, INK, bold=True)
        for tick in (0, 2, 4, 5, 6, 8, 10):
            x = start + 34*tick
            fig.line(x, 79, x, 260, RUST if tick == 5 else LINE, 1.3, "5 3" if tick == 5 else "none")
            fig.text(x, 282, tick, 14, RUST if tick == 5 else MUTED, "middle")
        for i, (a, b) in enumerate(zip(values[s, "B0"], values[s, "B1"])):
            y = 93 + i*30
            fig.text(start-12, y+5, f"初值 {i+1}", 14, MUTED, "end")
            fig.line(start+34*a, y, start+34*b, y, "#a6bac5", 2.5)
            fig.mark(start+34*a, y, BLUE, f"B0 {a:.3f} mm")
            fig.mark(start+34*b, y, GREEN, f"B1 {b:.3f} mm", True)
        fig.text(start+182, 313, "质心偏差（mm）", 15, MUTED, "middle")
    return fig


def plate_plot(series, rows):
    fig = Figure(527, "底板五帧的孔心、轴线偏差与加噪前后变化，按方法分列")
    for k, (metric, title, unit) in enumerate([
        ("hole_lateral_mm", "孔心横向偏差", "mm"), ("axis_deg", "轴夹角", "°"),
        ("noise_shift_mm", "加噪后孔心移动", "mm"), ("noise_tilt_deg", "加噪后轴转动", "°"),
    ]):
        x, y = 5 + (k % 2)*486, 4 + (k // 2)*263
        sigma = "2" if k >= 2 else "0"
        methods = ("A1", *METHODS)
        matrix = np.array([[np.median([float(rows[s, m, sigma, t][metric]) for t in range(TRIALS)])
                            for m in methods] for s in series])
        fig.text(x+5, y+22, f"{title}（{unit}）", 17, INK, bold=True)
        fig.text(x+456, y+22, "原始实扫" if k < 2 else "附加 σ = 2 mm", 14, MUTED, "end")
        for j, label in enumerate(["直接拟合", "完整 →", "可见 →", "← 完整", "← 可见"]):
            fig.text(x+101+j*80, y+53, label, 14, MUTED, "middle")
        for i, row in enumerate(matrix):
            fig.text(x+5, y+83+i*37, f"第 {i+1} 帧", 14, MUTED)
            for j, z in enumerate(row):
                tone = np.sqrt(z / matrix.max())
                rgb = np.rint(np.array([244, 249, 251]) - tone*np.array([115, 61, 37])).astype(int)
                fig.rect(x+62+j*80, y+60+i*37, 78, 35, "rgb(%d,%d,%d)" % tuple(rgb), 2)
                fig.text(x+101+j*80, y+83+i*37, f"{z:.2f}", 15, INK, "middle")
    return fig


def rim_plot(root, series, metadata, rows):
    """Figure 9, redrawn as SVG with a raster point layer."""
    fig = Figure(450, "底板第一帧实扫和五帧孔心偏差")
    s = series[0]
    ref = np.array(metadata[s]["transformation"][0])
    _, center = sample_model(root / "CAD" / f"{PLATE}.stl", metadata[s]["scale"],
                             np.random.default_rng([SEED, 0, 0]))
    hole, _ = opening((ref[:3, :3], ref[:3, 3]*1000), center)
    local = (read_scan(root / "point_clouds" / "filtered" / f"{s}_Source.ply") - hole) @ ref[:3, :3]
    im = Image.new("RGB", (1080, 1080), "white")
    draw = ImageDraw.Draw(im)
    for x, _, z in local:
        u, v = 540 + 4.5*x, 480 - 4.5*z
        draw.ellipse((u-1.4, v-1.4, u+1.4, v+1.4), fill=BLUE)
    fig.text(25, 28, "第 1 帧 · 参考孔沿与实测点", 18, bold=True)
    fig.image(20, 49, im, 360, 360)
    fig.parts.append(f'<circle cx="200" cy="209" r="30.75" fill="none" stroke="{RUST}" '
                     'stroke-width="2" stroke-dasharray="5 3"/>')
    fig.text(200, 437, "CAD 局部 X–Z 平面 · 虚线半径 20.5 mm", 14, MUTED, "middle")
    fig.text(420, 28, "孔心横向偏差（mm）", 18, bold=True)
    for i, (name, color) in enumerate([("完整 CAD", BLUE), ("可见 CAD", GREEN), ("直接拟合", RUST)]):
        fig.mark(438+152*i, 60, color, name, i == 1)
        fig.text(450+152*i, 65, name, 15, color)
    for tick in range(5):
        x = 500 + 96*tick
        fig.line(x, 90, x, 397)
        fig.text(x, 424, tick, 14, MUTED, "middle")
    for i, scan in enumerate(series):
        y = 122 + 60*i
        fig.text(420, y+5, f"第 {i+1} 帧")
        values = [np.median([float(rows[scan, m, "0", t]["hole_lateral_mm"])
                             for t in range(TRIALS)]) for m in ("B0", "B1", "A1")]
        xs = [500+96*v for v in values]
        fig.line(xs[0], y, xs[1], y, "#97adbb", 3)
        for j, color in enumerate((BLUE, GREEN, RUST)):
            fig.mark(xs[j], y-9 if j == 2 else y, color, f"{values[j]:.3f} mm", j == 1)
    return fig


def dropout_plot(path):
    """Figure 11. Derive the return counts from solver outputs."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fig = Figure(262, "局部删点与各方法的返回次数")
    fig.parts.append('<defs><pattern id="cut" width="8" height="8" patternUnits="userSpaceOnUse">'
                     '<rect width="8" height="8" fill="#ffeddc"/><path d="M0 8L8 0" '
                     'stroke="#d88042" stroke-width="1.6"/></pattern></defs>')
    for i, (level, title, cut) in enumerate([
        ("original", "原始实扫", 45), ("edge", "切去一侧边缘", 10),
        ("half", "切至孔心", 0), ("across", "越过孔心", -30),
    ]):
        x = 120 + i*240
        fig.text(x, 31, title, 18, INK, "middle", True)
        fig.rect(x-57, 47, 114, 114, "#dceef3")
        fig.parts.append(f'<circle cx="{x}" cy="104" r="26" fill="white"/>')
        fig.rect(x+cut*114/90, 47, (45-cut)*114/90, 114, "url(#cut)")
        fig.parts.append(f'<circle cx="{x}" cy="104" r="26" stroke="{INK}" fill="none" stroke-dasharray="5 3"/>')
        def count(m):
            trials = [r for r in rows if r["level"] == level and r["method"] == m]
            return f"{sum(int(r['returned']) for r in trials)} / {len(trials)}"
        cad = {count(m) for m in METHODS}
        if len(cad) != 1:
            raise ValueError("CAD return counts differ. Display each branch separately.")
        fig.text(x, 199, "直接拟合    "+count("A1"), 16, RUST, "middle")
        fig.text(x, 232, "各 CAD 组    "+cad.pop(), 16, GREEN, "middle")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("datasets", "csv", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dropout", type=Path, help="Also draw figure 11 from dropout.csv")
    args = parser.parse_args(argv)
    metadata = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in
                sorted((args.datasets / "ground_truth" / "filtered").glob("*.json"))}
    scans = {n: [s for s, r in metadata.items() if r["name"] == n] for n in LABELS}
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    rows = {(r["scan"], r["method"], r["added_sigma_mm"], int(r["trial"])): r for r in records}
    if len(rows) != len(records) or len(rows) != 2040 or sum(map(len, scans.values())) != 50:
        parser.error("Expected all 50 scans and 2040 unique estimates from the full probe")
    values = {(s, m): [float(rows[s, m, "0", t]["centroid_mm"]) for t in range(TRIALS)]
              for s in metadata for m in METHODS}
    args.output.mkdir(parents=True, exist_ok=True)
    atlas(args.datasets, metadata, scans).write(args.output / "atlas.svg")
    gain_plot(scans, values).write(args.output / "gains.svg")
    cases(values).write(args.output / "cases.svg")
    rim_plot(args.datasets, scans[PLATE], metadata, rows).write(args.output / "rim.svg")
    plate_plot(scans[PLATE], rows).write(args.output / "plate.svg")
    if args.dropout:
        dropout_plot(args.dropout).write(args.output / "dropout.svg")
    with (args.output / "scans.csv").open("w", encoding="utf-8", newline="") as f:
        output = csv.writer(f)
        output.writerow(["model", "scan", "points", *[m+"_mm" for m in METHODS],
                         "gain_mm", "reverse_gain_mm"])
        for n, series in scans.items():
            for s in series:
                a, b, c, d = (np.median(values[s, m]) for m in METHODS)
                cloud = read_scan(args.datasets / "point_clouds" / "filtered" / f"{s}_Source.ply")
                output.writerow([n, s, len(cloud), a, b, c, d, a-b, c-d])


if __name__ == "__main__":
    main()
