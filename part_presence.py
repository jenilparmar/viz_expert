"""
Problem 1 — which CAD parts are in the real photo.

The mask is already aligned with the CAD render and the real photo.
Each entry in the JSON has a stencil value. Pixels with that value in
the mask belong to that part.

A part is marked absent when its patch in the real photo no longer
looks like a part:

- The patch is almost flat (gray standard deviation under 8). That is
  a bolt or washer that was removed and filled in.
- Or the patch is fastener-sized, darker than the metal around it, and
  low in texture. That is an empty hole.

Parts with no mask pixels are not in this camera view, so they are
reported separately and not drawn.

Usage (from this folder):

    py -3 part_presence.py

That runs every real image next to FG_00 / Mask_00_00 / 0000.json,
and the extracted TestCase2 folder if it is present.

    py -3 part_presence.py --data-dir path\\to\\folder --real BG_00.png

Outputs, per image, under results/:

    present_parts.jpg   CAD and real, present parts colored
    absent_parts.jpg    CAD and real, missing parts in red
    report.txt          one line per part
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

FLAT_STD = 8.0
HOLE_STD = 18.0
HOLE_DELTA = -4.0
HOLE_MIN_PIXELS = 1000
HOLE_MAX_PIXELS = 80000
MIN_PIXELS = 30

ROOT = Path(__file__).resolve().parent


def to_bgr(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def load_labels(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise SystemExit(f"Could not read mask: {path}")
    if mask.ndim == 2:
        return mask
    counts = [len(np.unique(mask[:, :, channel])) for channel in range(mask.shape[2])]
    return mask[:, :, int(np.argmax(counts))]


def load_parts(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        items = data
    else:
        items = next(value for value in data.values() if isinstance(value, list))
    parts = []
    for item in items:
        parts.append({"name": item["Name"], "stencil": int(item["StencilValue"])})
    return parts


def load_color(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    return image


def surrounding_delta(gray, labels, part_mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    dilated = cv2.dilate(part_mask.astype(np.uint8), kernel, iterations=2)
    ring = (dilated > 0) & (~part_mask) & (labels > 0)
    if int(ring.sum()) < 20:
        ring = (dilated > 0) & (~part_mask)
    if not np.any(ring):
        return 0.0
    return float(gray[part_mask].mean() - gray[ring].mean())


def classify(gray, labels, parts):
    rows = []
    for part in parts:
        mask = labels == part["stencil"]
        pixels = int(mask.sum())
        row = {
            "name": part["name"],
            "stencil": part["stencil"],
            "pixels": pixels,
            "std": None,
            "delta": None,
            "status": "not_in_view",
            "note": "no pixels in this mask",
        }
        if pixels < MIN_PIXELS:
            rows.append(row)
            continue

        inside = gray[mask]
        std = float(inside.std())
        row["std"] = std
        if std < FLAT_STD:
            row["status"] = "absent"
            row["note"] = "real patch is flat"
            rows.append(row)
            continue

        if HOLE_MIN_PIXELS <= pixels <= HOLE_MAX_PIXELS:
            delta = surrounding_delta(gray, labels, mask)
            row["delta"] = delta
            if delta < HOLE_DELTA and std < HOLE_STD:
                row["status"] = "absent"
                row["note"] = "dark hole, little texture"
                rows.append(row)
                continue

        row["status"] = "present"
        row["note"] = "visible structure in the real photo"
        rows.append(row)
    return rows


def color_for(stencil):
    hue = int((stencil * 37) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def paint(image, labels, id_to_color):
    base = to_bgr(image)
    if not id_to_color:
        return base
    painted = base.copy()
    selected = np.zeros(labels.shape, dtype=bool)
    for stencil, color in id_to_color.items():
        mask = labels == stencil
        if not np.any(mask):
            continue
        selected |= mask
        painted[mask] = color
    blended = cv2.addWeighted(base, 0.55, painted, 0.45, 0)
    base[selected] = blended[selected]
    for stencil, color in id_to_color.items():
        binary = ((labels == stencil).astype(np.uint8)) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, contours, -1, color, 3)
    return base


def label_parts(image, labels, rows):
    out = image.copy()
    for row in rows:
        mask = labels == row["stencil"]
        if not np.any(mask):
            continue
        ys, xs = np.where(mask)
        x = int(xs.mean())
        y = int(ys.mean())
        text = row["name"]
        if len(text) > 22:
            text = text[:20] + ".."
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.7, image.shape[1] / 2200)
        thickness = 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = min(max(8, x - tw // 2), image.shape[1] - tw - 8)
        y = min(max(th + 8, y), image.shape[0] - 8)
        cv2.rectangle(out, (x - 4, y - th - 6), (x + tw + 4, y + 6), (255, 255, 255), -1)
        cv2.putText(out, text, (x, y), font, scale, (0, 0, 180), thickness, cv2.LINE_AA)
    return out


def side_by_side(cad, real, title, footer):
    cad_bgr = cad if cad.ndim == 3 and cad.shape[2] == 3 else to_bgr(cad)
    real_bgr = real if real.ndim == 3 and real.shape[2] == 3 else to_bgr(real)
    gap = np.full((cad_bgr.shape[0], 16, 3), 255, np.uint8)
    pair = np.hstack([cad_bgr, gap, real_bgr])
    bar = np.full((96, pair.shape[1], 3), 255, np.uint8)
    foot = np.full((64, pair.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(bar, "CAD", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (70, 70, 70), 2, cv2.LINE_AA)
    cv2.putText(
        bar,
        "Real",
        (cad_bgr.shape[1] + 40, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (70, 70, 70),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        foot,
        "left: CAD     right: real photo     " + footer,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    canvas = np.vstack([bar, pair, foot])
    width = 1800
    scale = width / canvas.shape[1]
    return cv2.resize(canvas, (width, int(canvas.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def write_report(path, real_name, rows):
    present = [row for row in rows if row["status"] == "present"]
    absent = [row for row in rows if row["status"] == "not_in_view"]
    hidden = [row for row in rows if row["status"] == "not_in_view"]
    lines = [
        f"Real image: {real_name}",
        f"Present: {len(present)}    Absent: {len(absent)}    Not in this view: {len(hidden)}",
        "",
        f"{'status':<12} {'stencil':>7} {'pixels':>8} {'std':>8} {'delta':>8}  name",
        "-" * 88,
    ]
    order = {"absent": 0, "present": 1, "not_in_view": 2}
    for row in sorted(rows, key=lambda item: (order[item["status"]], item["stencil"])):
        std = "" if row["std"] is None else f"{row['std']:.1f}"
        delta = "" if row["delta"] is None else f"{row['delta']:.1f}"
        lines.append(
            f"{row['status']:<12} {row['stencil']:7d} {row['pixels']:8d} {std:>8} {delta:>8}  {row['name']}  ({row['note']})"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(present), len(absent), len(hidden)


def run_case(real_path, cad_path, mask_path, parts_path, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(mask_path)
    cad = load_color(cad_path)
    real = load_color(real_path)
    if to_bgr(cad).shape[:2] != labels.shape or to_bgr(real).shape[:2] != labels.shape:
        raise SystemExit(
            "CAD, real photo, and mask must be the same width and height. "
            f"cad={to_bgr(cad).shape[:2]} real={to_bgr(real).shape[:2]} mask={labels.shape}"
        )

    gray = cv2.cvtColor(to_bgr(real), cv2.COLOR_BGR2GRAY)
    rows = classify(real, labels, load_parts(parts_path))
    present_ids = {row["stencil"]: color_for(row["stencil"]) for row in rows if row["status"] == "present"}
    absent_rows = [row for row in rows if row["status"] == "absent"]
    absent_ids = {row["stencil"]: (0, 0, 220) for row in absent_rows}

    present_cad = paint(cad, labels, present_ids)
    present_real = paint(real, labels, present_ids)
    absent_cad = paint(cad, labels, absent_ids)
    absent_real = label_parts(paint(real, labels, absent_ids), labels, absent_rows)
    absent_cad = label_parts(absent_cad, labels, absent_rows)

    n_present, n_absent, n_hidden = write_report(out_dir / "report.txt", real_path.name, rows)
    footer = f"present {n_present}   absent {n_absent}   not in this view {n_hidden}"
    cv2.imwrite(
        str(out_dir / "present_parts.jpg"),
        side_by_side(present_cad, present_real, "Parts present in the real photo and in CAD", footer),
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    cv2.imwrite(
        str(out_dir / "absent_parts.jpg"),
        side_by_side(absent_cad, absent_real, "Parts absent in the real photo", footer),
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    print(f"{real_path.name}: present {n_present}, absent {n_absent}, not in view {n_hidden}")
    for row in absent_rows:
        print(f"  absent  {row['stencil']:>3}  {row['name']}")
    print(f"  wrote {out_dir}")
    return rows


def default_cases():
    cases = []
    cad = ROOT / "FG_00.png"
    mask = ROOT / "Mask_00_00.bmp"
    parts = ROOT / "0000.json"
    if cad.exists() and mask.exists() and parts.exists():
        for real_name in [
            "BG_00.png",
            "BG_00_TestImage.png",
            "BG_00_TestImage2.png",
            "BG_00_TestImage3.png",
        ]:
            real = ROOT / real_name
            if real.exists():
                cases.append((real, cad, mask, parts, ROOT / "results" / real.stem))

    case2 = ROOT / "TestCase2_raw" / "TestCase2"
    if (case2 / "BG_00.png").exists():
        cases.append(
            (
                case2 / "BG_00.png",
                case2 / "FG_00.png",
                case2 / "Mask_00_00.bmp",
                case2 / "0000.json",
                ROOT / "results" / "TestCase2",
            )
        )
    return cases


def main():
    parser = argparse.ArgumentParser(description="Mark CAD parts present or absent in a real photo.")
    parser.add_argument("--data-dir", type=Path, help="Folder with the CAD image, real image, mask, and JSON")
    parser.add_argument("--real", type=str, default="BG_00.png")
    parser.add_argument("--cad", type=str, default="FG_00.png")
    parser.add_argument("--mask", type=str, default="Mask_00_00.bmp")
    parser.add_argument("--parts", type=str, default="0000.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.data_dir:
        folder = args.data_dir
        out = args.out or (ROOT / "results" / folder.name)
        run_case(folder / args.real, folder / args.cad, folder / args.mask, folder / args.parts, out)
        return

    cases = default_cases()
    if not cases:
        raise SystemExit("No images found next to part_presence.py")
    for real, cad, mask, parts, out in cases:
        run_case(real, cad, mask, parts, out)


