"""Scanner profile from the scan of a colour chart: find the chart, measure its patches, fit the correction.

Works with every chart whose patches form a regular grid and for which the true colours are known: either from a
values file (IT8, CGATS or a simple table) or built in (charts.json). The grid follows from the names of the patches:
A1 ... L22 means 12 × 22. Whether the letters count rows or columns, and how the chart lies on the scanner, is tried out.
"""
from __future__ import annotations

import json
import os
import re

import cv2
import numpy as np

import scan_core as core

D50 = np.array([0.9642, 1.0, 0.8249])
# D50 -> D65 (Bradford) and XYZ -> linear sRGB
XYZ_TO_RGB = np.array([[3.1338561, -1.6168667, -0.4906146], [-0.9787684, 1.9161415, 0.0334540],
                       [0.0719453, -0.2289914, 1.4052427]])
WHITE = 0.92                 # this luminance becomes full white: bright coated paper


def lab_to_xyz(lab):
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    return np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * D50


def xyz_to_lab(xyz):
    t = np.maximum(xyz, 0) / D50
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


# ---------------------------------------------------------------- Values of a chart
PATCH = r"(\d?[A-Z]{1,2})0*(\d+)"
NAMES = {"L": "LAB_L", "A": "LAB_A", "B": "LAB_B", "L*": "LAB_L", "A*": "LAB_A", "B*": "LAB_B", "X": "XYZ_X", "Y": "XYZ_Y",
         "Z": "XYZ_Z", "RED": "RGB_R", "GREEN": "RGB_G", "BLUE": "RGB_B"}


def built_in():
    """Charts with published values: {name: {patch: XYZ}}."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts.json"), encoding="utf-8") as f:
        return {n: dict(zip(v, lab_to_xyz(np.array(list(v.values()))))) for n, v in json.load(f).items()}


def read_reference(path):
    """Values file -> {patch: XYZ with white = 1}. CGATS/IT8 text, or a table with a heading (Lab, XYZ or sRGB)."""
    with open(path, "rb") as f:
        raw = f.read(8_000_000)
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "replace")
    head = re.search(r"BEGIN_DATA_FORMAT\s(.*?)END_DATA_FORMAT", text, re.S)
    body = re.search(r"BEGIN_DATA\s(.*?)END_DATA\b", text, re.S)
    if head and body:
        fields = head[1].upper().split()
        rows = [re.findall(r'"([^"]*)"|(\S+)', x) for x in body[1].splitlines()]
        rows = [[a or b for a, b in x] for x in rows]
    else:
        lines = [x for x in text.splitlines() if x.strip()]
        cut = next((c for c in ("\t", ";", ",") if lines and lines[0].count(c) >= 3), None)
        rows = [[q.strip().strip('"') for q in x.split(cut)] for x in lines] if cut else []
        fields = [x.upper() for x in rows.pop(0)] if rows else []
        if "R" in fields and "G" in fields:
            fields = [{"R": "RGB_R", "G": "RGB_G", "B": "RGB_B"}.get(x, x) for x in fields]
        fields = [NAMES.get(x, x) for x in fields]
    kind = next((k for k in (("XYZ_X", "XYZ_Y", "XYZ_Z"), ("LAB_L", "LAB_A", "LAB_B"), ("RGB_R", "RGB_G", "RGB_B"))
                 if all(x in fields for x in k)), None)
    if kind is None:
        raise ValueError("This is not a values file that can be read. It has to be a text file (IT8, CGATS or a table) with "
                         "Lab, XYZ or sRGB values. It belongs to your chart: see its CD or the website of the manufacturer, "
                         "under the number printed on the chart.")
    cols = [fields.index(k) for k in kind]
    rows = [r for r in rows if len(r) >= len(fields)]
    # the column with names like A1; otherwise the patches count in their order
    name = max(range(len(fields)), key=lambda c: sum(bool(re.fullmatch(PATCH, r[c].upper())) for r in rows), default=0)
    ids, vals = [], []
    for r in rows:
        m = re.fullmatch(PATCH, r[name].upper())
        try:
            vals.append([float(r[c].replace(",", ".")) for c in cols])
        except ValueError:
            continue
        ids.append(m[1] + m[2] if m else str(len(vals)))
    if len(vals) < 12:
        raise ValueError("The values file holds too few patches.")
    v = np.array(vals)
    if kind[0] == "XYZ_X":
        v = v / (100 if v.max() > 2 else 1)
    elif kind[0] == "LAB_L":
        v = lab_to_xyz(v)
    else:
        v = v / (255 if v.max() > 1 else 1)
        v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ np.linalg.inv(XYZ_TO_RGB).T
    return dict(zip(ids, v))


def layouts(ref):
    """Possible grids for the names of the patches: [(columns, rows, [(patch, x, y)], extra)]."""
    named = {i: re.fullmatch(PATCH, i) for i in ref}
    grid = {i: (m[1], int(m[2])) for i, m in named.items() if m and m[1] != "GS"}
    if len(grid) >= 12:
        letters = sorted({a for a, _ in grid.values()}, key=lambda a: (len(a), a))
        first, last = min(n for _, n in grid.values()), max(n for _, n in grid.values())
        a = [(i, n - first + 0.5, letters.index(x) + 0.5) for i, (x, n) in grid.items()]
        c, r = last - first + 1, len(letters)
        # IT8.7/2: the grey scale below the grid is two patches wider
        extra = [(f"GS{i}", i - 0.5, 14.0) for i in range(24) if f"GS{i}" in ref] if (c, r) == (22, 12) else []
        return [(c, r, a, extra)] + ([] if extra else [(r, c, [(i, y, x) for i, x, y in a], [])])
    ids, out = list(ref), []
    for c in range(3, len(ids) // 3 + 1):          # only a list: every shape that fits
        if len(ids) % c == 0 and 1 / 3 <= c * c / len(ids) <= 3:
            r = len(ids) // c
            out.append((c, r, [(i, n % c + 0.5, n // c + 0.5) for n, i in enumerate(ids)], []))
            out.append((c, r, [(i, n // r + 0.5, n % r + 0.5) for n, i in enumerate(ids)], []))
    if not out:
        raise ValueError("The names of the patches do not form a grid.")
    return out


def _encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


# ---------------------------------------------------------------- Finding the grid
def _points(corners, dims, patches, n, size):
    """n × n measuring points in each patch; corners: outer corners of the grid."""
    c, r = dims
    h = cv2.getPerspectiveTransform(np.float32([[0, 0], [c, 0], [c, r], [0, r]]), np.float32(corners))
    d = (np.arange(n) - (n - 1) / 2) / max(n - 1, 1) * size
    p = np.array([[x + a, y + b] for _, x, y in patches for b in d for a in d], np.float32)
    return cv2.perspectiveTransform(p[None], h)[0].reshape(len(patches), n * n, 2)


def _sample(img, corners, dims, patches, n=5, size=0.5):
    p = _points(corners, dims, patches, n, size)
    return cv2.remap(img, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _agreement(mean, target):
    a, b = mean - mean.mean(axis=-2, keepdims=True), target - target.mean(axis=0)
    return ((a * b).sum(axis=-2) / (np.sqrt((a * a).sum(axis=-2) * (b * b).sum(axis=0)) + 1e-6)).mean(axis=-1)


def find_chart(rgb, ref):
    """Finds the chart in the scan: (outer corners of the grid from its first patch clockwise, layout, agreement 0...1).

    First within the largest object on the scanner, then everywhere.
    """
    best = None
    objects = core.detect(core.Scan("", rgb, "png", "RGB", {}))
    for o in sorted(objects, key=lambda o: -o.frame("edge").w * o.frame("edge").h)[:1]:
        f = o.frame("edge")
        part = core.cut(rgb, f, 0, (255, 255, 255), 0, "white", "RGB")
        got = _search(part, ref, 0.5)
        if got:
            e = np.float32(f.corners())
            back = got[0] / np.float32([part.shape[1], part.shape[0]])
            best = (e[0] + back[:, :1] * (e[1] - e[0]) + back[:, 1:] * (e[3] - e[0]), *got[1:])
    if best is None or best[2] < 0.85:
        got = _search(rgb, ref, 0.25)
        if got and (best is None or got[2] > best[2]):
            best = got
    if best is None:
        raise ValueError("The chart was not found in this scan.")
    return best


def _some(patches, n):
    """At most n patches, scattered over the whole chart."""
    if len(patches) <= n:
        return patches
    return [patches[i] for i in sorted(np.random.default_rng(1).permutation(len(patches))[:n])]


def _search(rgb, ref, share):
    """Slides the expected pattern over a small version in all sizes (from this share of the image on) and four
    directions, then adjusts the best places."""
    H, W = rgb.shape[:2]
    found = []
    for layout in layouts(ref):
        cols, rows, patches, _ = layout
        k = min(1.0, max(240, (4 if share < 0.4 else 3) / share * max(cols, rows)) / max(H, W))
        small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        some = _some(patches, 60)
        target = np.float32([_encode(XYZ_TO_RGB @ ref[i]) for i, _, _ in some])
        px, py = np.array([p[1] for p in some]), np.array([p[2] for p in some])
        for turn in range(4):
            img = np.ascontiguousarray(np.rot90(small, turn))
            h, w = img.shape[:2]
            pitch = min(w / cols, h / rows)
            smallest = max(2.5, share * max(w, h) / max(cols, rows))
            while pitch >= smallest:
                r = 2 * int(pitch * 0.25) + 1
                soft = cv2.blur(img, (r, r)).astype(np.float32)
                step = max(1.0, pitch * 0.45)
                x, y = np.arange(0, w - cols * pitch + 1, step), np.arange(0, h - rows * pitch + 1, step)
                gx, gy = (q.ravel() for q in np.meshgrid(x, y))
                for part in range(0, len(gx), 4096):
                    x, y = gx[part:part + 4096], gy[part:part + 4096]
                    cx = np.minimum((x[:, None] + px * pitch).astype(int), w - 1)
                    cy = np.minimum((y[:, None] + py * pitch).astype(int), h - 1)
                    q = _agreement(soft[cy, cx], target)
                    i = int(q.argmax())
                    c = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]) * pitch + np.float32([x[i], y[i]])
                    hh, ww = h, w
                    for _ in range(turn):          # back to the unrotated image, the order of the corners stays
                        c, hh, ww = np.stack([hh - c[:, 1], c[:, 0]], 1), ww, hh
                    found.append((float(q[i]), (c / k).astype(np.float32), layout))
                pitch *= 0.94
    found.sort(key=lambda f: -f[0])
    best = None
    for _, c, layout in found[:6]:
        c, q = refine_chart(rgb, c, layout, ref)
        if best is None or q > best[2]:
            best = (c, layout, q)
    return best


def refine_chart(rgb, corners, layout, ref):
    """Shift, turn and stretch the rectangle in ever smaller steps until every patch lies evenly within its colour.

    A flatbed scanner does not distort, so the grid stays a rectangle.
    """
    cols, rows, patches, _ = layout
    k = min(1.0, max(500, 24 * max(cols, rows)) / max(rgb.shape[:2]))
    img = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    patches = _some(patches, 200)
    target = np.float32([_encode(XYZ_TO_RGB @ ref[i]) for i, _, _ in patches])
    c = np.float32(corners) * k
    u, v = c[1] - c[0], c[3] - c[0]
    a, turned = np.arctan2(u[1], u[0]), u[0] * v[1] - u[1] * v[0] < 0
    p = np.array([*c.mean(axis=0), np.linalg.norm(u), np.linalg.norm(v), a])
    unit = np.array([1, 1, 1, 1, 2 / np.linalg.norm(u)])

    def shape(p):
        u = np.array([np.cos(p[4]), np.sin(p[4])])
        v = np.array([-u[1], u[0]]) * (-1 if turned else 1)
        return np.float32([p[:2] + s * u * p[2] / 2 + t * v * p[3] / 2 for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def rate(p):
        s = _sample(img, shape(p), (cols, rows), patches, 3, 0.62)
        return _agreement(s.mean(axis=1), target) - 3 * s.std(axis=1).mean() / 255
    q = rate(p)
    step = p[2] / cols * 2            # whole patches first: the neighbouring position looks similar
    ways = [np.eye(5)[i] * s for i in range(5) for s in (1, -1)]
    ways += [np.array([sx, 0, sw, 0, 0]) for sx in (0.5, -0.5) for sw in (1, -1)]      # one side alone
    ways += [np.array([0, sy, 0, sh, 0]) for sy in (0.5, -0.5) for sh in (1, -1)]
    while step > 0.05:
        better = False
        for d in ways:
            n = p + d * unit * step
            s = rate(n)
            if s > q:
                p, q, better = n, s, True
        if not better:
            step /= 2
    c = shape(p)
    return c / k, float(_agreement(_sample(img, c, (cols, rows), patches, 3, 0.4).mean(axis=1), target))


# ---------------------------------------------------------------- Fitting
KNOTS = np.linspace(0, 1, 17)


def _hat(x):
    """Weights of the curve knots for each value."""
    i = np.clip((x * 16).astype(int), 0, 15)
    f = x * 16 - i
    a = np.zeros((len(x), 17))
    a[np.arange(len(x)), i], a[np.arange(len(x)), i + 1] = 1 - f, f
    return a


def _terms(lin, degree):
    if degree == 1:
        return lin
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    return np.stack([r, g, b, np.sqrt(r * g), np.sqrt(g * b), np.sqrt(b * r)], -1)


def _fit(dev, rgb, w, degree):
    """Curves per channel and a matrix, in turn. Errors count as the eye sees them (w)."""
    curves = np.repeat(np.where(KNOTS <= 0.04045, KNOTS / 12.92, ((KNOTS + 0.055) / 1.055) ** 2.4)[:, None], 3, 1)
    hats = [_hat(dev[:, c]) for c in range(3)]
    bend = np.diff(np.eye(17), 2, axis=0) * 0.6
    for _ in range(12):
        lin = np.stack([hats[c] @ curves[:, c] for c in range(3)], 1)
        m = np.linalg.lstsq(lin * w[:, None], rgb * w[:, None], rcond=None)[0]
        want = rgb @ np.linalg.pinv(m)
        for c in range(3):
            # relative smoothness: dark knots are small numbers
            scale = 1 / np.maximum(curves[1:-1, c], 0.02)
            a = np.vstack([hats[c] * w[:, None], bend * scale[:, None]])
            v = np.linalg.lstsq(a, np.concatenate([want[:, c] * w, np.zeros(15)]), rcond=None)[0]
            curves[:, c] = np.maximum.accumulate(np.maximum(v, 0))
    lin = np.stack([hats[c] @ curves[:, c] for c in range(3)], 1)
    t = _terms(lin, degree)
    m = np.linalg.lstsq(np.vstack([t * w[:, None], np.eye(t.shape[1]) * 1e-3]),
                        np.vstack([rgb * w[:, None], np.zeros((t.shape[1], 3))]), rcond=None)[0]
    return curves, m


def _predict(model, dev):
    curves, m = model
    lin = np.stack([_hat(dev[:, c]) @ curves[:, c] for c in range(3)], 1)
    return _terms(lin, 1 if len(m) == 3 else 2) @ m


def delta_e(rgb_a, rgb_b):
    """Visible difference (CIEDE2000) between linear colours."""
    back = np.linalg.inv(XYZ_TO_RGB).T
    (L1, a1, b1), (L2, a2, b2) = xyz_to_lab(rgb_a @ back).T, xyz_to_lab(rgb_b @ back).T
    c = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 1.5 - 0.5 * np.sqrt(c ** 7 / (c ** 7 + 25.0 ** 7))
    a1, a2 = a1 * g, a2 * g
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = (h2 - h1 + 180) % 360 - 180
    dh = np.where(C1 * C2 == 0, 0, dh)
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh / 2))
    L, C, h = (L1 + L2) / 2, (C1 + C2) / 2, h1 + dh / 2
    t = (1 - 0.17 * np.cos(np.radians(h - 30)) + 0.24 * np.cos(np.radians(2 * h))
         + 0.32 * np.cos(np.radians(3 * h + 6)) - 0.20 * np.cos(np.radians(4 * h - 63)))
    sl = 1 + 0.015 * (L - 50) ** 2 / np.sqrt(20 + (L - 50) ** 2)
    sc, sh = 1 + 0.045 * C, 1 + 0.015 * C * t
    rt = -2 * np.sqrt(C ** 7 / (C ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((h % 360) - 275) / 25) ** 2)))
    x, y, z = (L2 - L1) / sl, (C2 - C1) / sc, dH / sh
    return np.sqrt(np.maximum(x * x + y * y + z * z + rt * y * z, 0))


def measure(scan, corners, layout):
    """Mean colour (0...1) of each patch in the full scan."""
    a = scan.arr[..., :3]
    n = float(np.iinfo(a.dtype).max)
    H, W = a.shape[:2]
    cols, rows, patches, extra = layout
    if extra:                    # only if it lies within the scan
        p = _points(corners, (cols, rows), extra, 2, 0.6)
        if p.min() >= 0 and p[..., 0].max() < W and p[..., 1].max() < H:
            patches = patches + extra
    s = _sample(np.ascontiguousarray(a), corners, (cols, rows), patches, 21, 0.45) / n
    return {i: np.median(v, axis=0) for (i, _, _), v in zip(patches, s)}


def create(scan, ref, corners, layout):
    """Correction for this scanner as plain data, with the mean difference before and after."""
    if scan.crop_mode not in ("RGB", "RGBA"):
        raise ValueError("The chart has to be scanned in colour (RGB).")
    got = measure(scan, corners, layout)
    ids = [i for i in got if i in ref]
    dev, xyz = np.array([got[i] for i in ids], float), np.array([ref[i] for i in ids])
    # The grey scale only helps if it is where it is expected (some charts have another strip there)
    main = np.array([not i.startswith("GS") for i in ids])
    rgb = xyz @ XYZ_TO_RGB.T
    w = 1 / np.maximum(xyz[:, 1], 0.01) ** (2 / 3)
    if (~main).any():
        q = np.corrcoef(dev[~main].mean(axis=1), np.cbrt(xyz[~main, 1]))[0, 1]
        if q < 0.97:
            ids, dev, rgb, w = [i for i, k in zip(ids, main) if k], dev[main], rgb[main], w[main]
    # The simple form unless the larger one is clearly better on patches it has not seen
    fold = np.arange(len(dev)) * 7 % 5
    errors = []
    for degree in (1, 2):
        e = np.zeros(len(dev))
        for k in range(5):
            t = fold != k
            e[~t] = delta_e(_predict(_fit(dev[t], rgb[t], w[t], degree), dev[~t]), rgb[~t])
        errors.append(e.mean())
    degree = 2 if errors[1] < 0.93 * errors[0] else 1
    curves, m = _fit(dev, rgb, w, degree)
    before = np.where(dev <= 0.04045, dev / 12.92, ((dev + 0.055) / 1.055) ** 2.4)
    return dict(curves=curves.T.round(6).tolist(), matrix=(m / WHITE).round(6).tolist(),
                before=round(float(delta_e(before * WHITE, rgb).mean()), 2), after=round(float(errors[degree - 1]), 2),
                patches=len(ids), clipped=round(float((dev.max(axis=1) > 0.996).mean()), 3), icc=core.icc_name(scan))
