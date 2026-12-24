"""MBscancrop - image core: load, find the objects, crop, save.

Principle: the original is only read. Cropping and rotating always work directly
on the original, in a single step, and the result is saved in the same format
with the same bit depth, resolution (dpi) and colour profile.
"""
from __future__ import annotations

import io
import math
import os
import re
import shutil
import struct
import threading
import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin, PngImagePlugin

Image.MAX_IMAGE_PIXELS = None  # large scans are normal here
EXTENSIONS = (".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif", ".jp2", ".avif", ".pdf")
EXTENSION_BY_KIND = {"jpeg": (".jpg", ".jpeg", ".jpe", ".jfif"), "png": (".png",), "tiff": (".tif", ".tiff"),
                 "bmp": (".bmp",), "webp": (".webp",)}
MB_EXTENSIONS = (".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".gif", ".pdf")     # accepted by the Cover Art Archive

MB_TYPES = ["Front", "Back", "Booklet", "Medium", "Tray", "Obi", "Spine", "Track",
            "Liner", "Sticker", "Poster", "Matrix/Runout", "Top", "Bottom", "Panel",
            "Watermark", "Raw/Unedited", "Other"]
# The order in which the images appear on a release
TYPE_RANK = ["Front", "Booklet", "Obi", "Liner", "Panel", "Poster", "Sticker", "Medium",
            "Matrix/Runout", "Tray", "Back", "Spine", "Top", "Bottom", "Track", "Other",
            "Watermark", "Raw/Unedited"]


# ---------------------------------------------------------------- Standard sizes
# (group, name, width mm, height mm, likely types - empty if the size is ambiguous)
# Height 0: round, width = diameter. Manufacturers differ by 1-2 mm.
FORMATS = [
    ("CD", "Booklet or front", 120, 120, ()),
    ("CD", "Booklet, double page", 240, 120, ("Booklet",)),
    ("CD", "Tray card with both spines", 150, 118, ("Back", "Spine")),
    ("CD", "Tray card without spines", 137, 118, ()),
    ("CD", "Digipak, one panel", 139.5, 125.5, ()),
    ("CD", "CD or DVD (round)", 120, 0, ("Medium",)),
    ("CD", "Mini CD (round)", 80, 0, ("Medium",)),
    ("Vinyl", "12″ sleeve", 313, 313, ()),
    ("Vinyl", "12″ gatefold, open", 638, 314, ()),
    ("Vinyl", "12″ inner sleeve", 305, 305, ("Liner",)),
    ("Vinyl", "10″ sleeve", 265, 265, ()),
    ("Vinyl", "7″ sleeve", 180, 180, ()),
    ("Vinyl", "7″ sleeve, large", 185, 185, ()),
    ("Vinyl", "12″/10″ label (round)", 100, 0, ("Medium",)),
    ("Vinyl", "7″ label (round)", 92, 0, ("Medium",)),
    ("Cassette", "J-card, front only", 65.1, 101.6, ()),
    ("Cassette", "J-card, unfolded", 104.8, 101.6, ("Front", "Back", "Spine")),
    ("Cassette", "J-card, short flap", 90.5, 101.6, ("Front", "Back", "Spine")),
    ("Cassette", "J-card, 4 panels", 168.3, 101.6, ()),
    ("Cassette", "Spine", 12.7, 101.6, ("Spine",)),
    ("Cassette", "Cassette itself", 101.6, 63.5, ()),
    ("DVD and Blu-ray", "DVD insert, whole", 273, 183, ("Front", "Back", "Spine")),
    ("DVD and Blu-ray", "DVD front", 129.5, 183, ()),
    ("DVD and Blu-ray", "Blu-ray insert, whole", 268.7, 148.4, ("Front", "Back", "Spine")),
    ("DVD and Blu-ray", "Blu-ray front", 128.4, 148.4, ()),
    ("MiniDisc", "J-card, unfolded", 84.5, 73, ("Front", "Back", "Spine")),
    ("MiniDisc", "J-card, front only", 68, 73, ()),
    ("MiniDisc", "MiniDisc itself", 72, 68, ("Medium",)),
    ("General", "Square", 1, 1, ()),
    ("General", "Twice as wide as high", 2, 1, ()),
    ("General", "Photo 3:2", 3, 2, ()),
    ("General", "4:3", 4, 3, ()),
]


def matching_formats(b, h, round_shape=False):
    """Standard sizes that match a measured object (mm), closest first."""
    out = []
    for f in FORMATS:
        _, _, fb, fh, _ = f
        if fb < 10 or (fh == 0) != round_shape:
            continue
        targets = [(fb, fb)] if round_shape else [(fb, fh), (fh, fb)]
        off = min(max(abs(b - x), abs(h - y)) for x, y in targets)
        if off <= max(1.6, 0.012 * max(fb, fh)):
            out.append((off, f))
    return [f for _, f in sorted(out, key=lambda q: q[0])]


def to_ratio(r, v, expand=False):
    """Bring a frame to the ratio v around its centre - reduced or expanded, never distorted.

    Portrait or landscape follows the frame itself.
    """
    a = r.w / r.h
    v = max(v, 1 / v) if a >= 1 else min(v, 1 / v)
    n = Frame(r.cx, r.cy, r.w, r.h, r.angle)
    if (a > v) != expand:
        n.w = r.h * v
    else:
        n.h = r.w / v
    return n


# ---------------------------------------------------------------- Colour
# Everything at 0 (and neutral = None) means that nothing is calculated at all.
COLOUR_NEUTRAL = dict(neutral=None, warmth=0, tint=0, brightness=0, contrast=0, saturation=0, black=0, white=0)


def colour_active(f):
    """f: slider settings, or a list of steps (chart correction of a scanner profile, slider settings)."""
    if isinstance(f, list):
        return any(colour_active(x) for x in f)
    return bool(f) and ("matrix" in f or any(f.get(k) not in (None, 0) for k in COLOUR_NEUTRAL))


def _apply_chart(a, f):
    """Correction measured with a colour chart: tone curve per channel, then a mixture of the channels to sRGB."""
    n = int(np.iinfo(a.dtype).max)
    x = np.linspace(0, 1, n + 1)
    curves = [np.interp(x, np.linspace(0, 1, len(c)), c).astype(np.float32) for c in f["curves"]]
    m = np.array(f["matrix"], np.float32)
    v = np.linspace(0, 1, 65536)
    encode = np.round(np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055) * n).astype(a.dtype)
    out = a.copy()
    for y in range(0, a.shape[0], 256):
        t = a[y:y + 256]
        r, g, b = (curves[c][t[..., c]] for c in range(3))
        terms = [r, g, b] if len(m) == 3 else [r, g, b, np.sqrt(r * g), np.sqrt(g * b), np.sqrt(b * r)]
        for c in range(3):
            q = sum(z * m[i, c] for i, z in enumerate(terms))
            out[y:y + 256, :, c] = encode[(np.clip(q, 0, 1) * 65535 + 0.5).astype(np.int32)]
    return out


def icc_name(scan):
    """Name of the colour profile in the scan ("" without one)."""
    if not scan.meta.get("icc"):
        return ""
    from PIL import ImageCms
    try:
        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(scan.meta["icc"]))).strip()
    except (ImageCms.PyCMSError, OSError):
        return "?"


def _colour_curves(f, n):
    """One table per channel from the tones of the scan to 0...1."""
    x = np.arange(n + 1, dtype=np.float32) / n
    ref = f.get("neutral")
    mul = np.ones(3)
    if ref:
        ref = np.maximum(np.array(ref, float), 0.02)
        mul = ref.max() / ref
    t, g = f.get("warmth", 0) / 100, f.get("tint", 0) / 100
    mul = mul * np.array([1 + 0.18 * t, 1 - 0.12 * g, 1 - 0.18 * t])
    s, w = 0.4 * f.get("black", 0) / 100, 1 - 0.4 * f.get("white", 0) / 100
    gamma, k = 2.0 ** (-f.get("brightness", 0) / 100), f.get("contrast", 0) / 100
    out = []
    for m in mul:
        y = np.clip((x * m - s) / (w - s), 0, 1) ** gamma
        y = y + k * (y * y * (3 - 2 * y) - y) if k > 0 else 0.5 + (y - 0.5) * (1 + 0.6 * k)
        out.append(y.astype(np.float32))
    return out


def apply_colour(a, crop_mode, f):
    """Colour correction in the bit depth of the scan. Without a setting the very same image comes back."""
    if not colour_active(f):
        return a
    if crop_mode == "CMYK":
        raise ValueError("Colour correction is not possible for CMYK scans")
    if isinstance(f, list):
        for x in f:
            a = apply_colour(a, crop_mode, x)
        return a
    if "matrix" in f:
        return _apply_chart(a, f) if crop_mode in ("RGB", "RGBA") else a
    n = int(np.iinfo(a.dtype).max)
    if crop_mode in ("L", "LA"):
        curve = np.round(_colour_curves(dict(f, neutral=None, warmth=0, tint=0), n)[0] * n).astype(a.dtype)
        out = a.copy()
        if a.ndim == 2:
            return curve[a]
        out[..., 0] = curve[a[..., 0]]
        return out
    curves, sat = _colour_curves(f, n), 1 + f.get("saturation", 0) / 100
    out = a.copy()
    for y in range(0, a.shape[0], 256):              # in strips, so that large scans fit into memory
        t = a[y:y + 256]
        if sat == 1:
            for c in range(3):
                out[y:y + 256, :, c] = np.round(curves[c] * n).astype(a.dtype)[t[..., c]]
            continue
        x = np.stack([curves[c][t[..., c]] for c in range(3)], -1)
        grey = (x @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
        out[y:y + 256, :, :3] = np.round(np.clip(grey + (x - grey) * sat, 0, 1) * n).astype(a.dtype)
    return out


def find_paper_white(rgb):
    """Colour of the bright, almost colourless paper in the image (0...1 per channel) or None."""
    x = rgb.reshape(-1, 3)[::max(1, rgb.shape[0] * rgb.shape[1] // 200000)].astype(np.float32)
    brightness, chroma = x.mean(axis=1), x.max(axis=1) - x.min(axis=1)
    cand = x[(brightness > 170) & (chroma < 45)]
    if len(cand) < 0.02 * len(x):
        return None
    h = cand.mean(axis=1)
    top = cand[h >= np.percentile(h, 60)]
    return tuple(float(v) / 255 for v in np.median(top, axis=0))


# ---------------------------------------------------------------- Loading

@dataclass
class Scan:
    file_path: str
    arr: np.ndarray            # H×W or H×W×C, channels in RGB order
    art: str                   # jpeg | png | tiff | bmp | webp
    crop_mode: str                 # L LA RGB RGBA CMYK
    meta: dict = field(default_factory=dict)

    @property
    def dims(self):
        return self.arr.shape[1], self.arr.shape[0]

    def rgb8(self, max_side=None):
        a = self.arr
        if max_side and max(a.shape[:2]) > max_side:
            f = max_side / max(a.shape[:2])
            a = cv2.resize(a, (max(1, round(a.shape[1] * f)), max(1, round(a.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
            if a.ndim == 2 and self.arr.ndim == 3:
                a = a[..., None]
        return to_rgb8(a, self.crop_mode)


def to_rgb8(a, crop_mode):
    if a.dtype == np.uint16:
        a = cv2.convertScaleAbs(a, alpha=1 / 257.0).reshape(a.shape)
    if crop_mode == "CMYK":
        return np.ascontiguousarray(np.array(Image.fromarray(np.ascontiguousarray(a), "CMYK").convert("RGB")))
    if crop_mode in ("L", "LA"):
        g = a if a.ndim == 2 else a[..., 0]
        return cv2.cvtColor(np.ascontiguousarray(g), cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(a[..., :3])


def _orientation(arr, o):
    return {2: lambda a: a[:, ::-1], 3: lambda a: a[::-1, ::-1], 4: lambda a: a[::-1],
            5: lambda a: np.swapaxes(a, 0, 1), 6: lambda a: np.rot90(a, -1),
            7: lambda a: np.swapaxes(a[::-1, ::-1], 0, 1), 8: lambda a: np.rot90(a, 1),
            }.get(o, lambda a: a)(arr)


def _exif(im, meta):
    """Keep the EXIF data, but apply its orientation and then set it to neutral."""
    ex = im.getexif()
    o = ex.get(0x0112, 1)
    if len(ex):
        if 0x0112 in ex:
            ex[0x0112] = 1
        meta["exif"] = ex.tobytes()
    if o != 1:
        meta["oriented"] = True
    return o


def page_count(file_path):
    """Number of scans in the file (multi-page TIFF and PDF)."""
    end = os.path.splitext(file_path)[1].lower()
    try:
        if end == ".pdf":
            import pypdfium2
            with _PDF_LOCK:
                d = pypdfium2.PdfDocument(file_path)
                try:
                    return len(d)
                finally:
                    d.close()
        if end in (".tif", ".tiff"):
            import tifffile
            with tifffile.TiffFile(file_path) as t:
                large = [i for i, p in enumerate(t.pages) if not getattr(p, "is_reduced", False)]
                return max(1, len(large))
    except Exception:
        pass            # loading reports the error in plain words then
    return 1


_PDF_LOCK = threading.Lock()      # PDFium does not allow simultaneous access


def _load_pdf(file_path, page) -> Scan:
    """Scan from a PDF. If the page holds exactly one image, it is taken out unchanged."""
    import pypdfium2
    import pypdfium2.raw as raw_api
    with _PDF_LOCK:
        try:
            d = pypdfium2.PdfDocument(file_path)
        except pypdfium2.PdfiumError:
            raise ValueError("The PDF is damaged or protected by a password")
        try:
            s = d[page]
            scans = list(s.get_objects(filter=[raw_api.FPDF_PAGEOBJ_IMAGE], max_depth=4))
            rotation, sb, sh = s.get_rotation(), *s.get_mediabox()[2:]
            raw_bytes = a = None
            dpi = 300.0
            if len(scans) == 1:
                b = scans[0]
                x0, y0, x1, y1 = b.get_bounds()
                bw, _ = b.get_px_size()
                dpi = bw / max(1e-6, (x1 - x0) / 72)
                m = b.get_matrix()
                straight = m.a > 0 and m.d > 0 and abs(m.b) + abs(m.c) < 0.01 * (m.a + m.d)
                if straight and (x1 - x0) * (y1 - y0) > 0.6 * sb * sh:
                    if list(b.get_filters()) == ["DCTDecode"]:
                        raw_bytes = bytes(b.get_data())
                    else:
                        a = _pdf_field(b.get_bitmap(render=False))
            if raw_bytes is None and a is None:
                dpi, rotation = float(min(600, max(300, dpi if scans else 300))), 0
                a = _pdf_field(s.render(scale=dpi / 72))
        finally:
            d.close()
    if raw_bytes is not None:
        x = _load_bytes(file_path, raw_bytes)
    else:
        x = Scan(file_path, a, "png", "L" if a.ndim == 2 else "RGB", {})
    x.meta["dpi"] = (round(dpi, 2),) * 2
    x.meta["part"] = True
    if rotation:
        x.arr = np.ascontiguousarray(np.rot90(x.arr, -(rotation // 90)))
    return x


def _pdf_field(b):
    a = np.array(b.to_numpy())
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        return a.astype(np.uint8)
    return np.ascontiguousarray(a[..., :3] if b.mode.startswith("RGB") else a[..., 2::-1])


def load_scan(file_path, page=0) -> Scan:
    end = os.path.splitext(file_path)[1].lower()
    if end in (".tif", ".tiff"):
        return _load_tiff(file_path, page)
    if end == ".pdf":
        return _load_pdf(file_path, page)
    with open(file_path, "rb") as f:
        return _load_bytes(file_path, f.read())


def _load_bytes(file_path, raw_bytes) -> Scan:
    try:
        im = Image.open(io.BytesIO(raw_bytes))
    except Image.UnidentifiedImageError:
        raise ValueError("not a readable image")
    # Formats that are not written here (GIF, JPEG 2000, AVIF) are passed on as PNG
    art = {"JPEG": "jpeg", "MPO": "jpeg", "PNG": "png", "BMP": "bmp", "WEBP": "webp",
           "TIFF": "tiff"}.get(im.format, "png")
    if art == "tiff":
        return _load_tiff(file_path, 0)
    is_png = im.format == "PNG"
    meta = {}
    if im.info.get("icc_profile"):
        meta["icc"] = im.info["icc_profile"]
    if im.info.get("dpi"):
        meta["dpi"] = tuple(float(x) for x in im.info["dpi"])
    o = _exif(im, meta)
    if art == "jpeg":
        meta["qtables"] = {k: list(v) for k, v in im.quantization.items()}
        meta["sampling"] = JpegImagePlugin.get_sampling(im)
        meta["is_progressive"] = bool(im.info.get("progressive"))
    if is_png:
        meta["colour"] = _png_colour(raw_bytes)
    if art == "webp":
        meta["lossless"] = b"VP8L" in raw_bytes[:64] or b"VP8L" in raw_bytes[:4096]
    if is_png and raw_bytes[24] == 16:
        a = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError("PNG not readable")
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        crop_mode = "L" if a.ndim == 2 else ("RGBA" if a.shape[2] == 4 else "RGB")
    else:
        if im.mode == "1":
            im = im.convert("L")
        elif im.mode == "P" or im.mode == "PA":
            im = im.convert("RGBA" if "transparency" in im.info or im.mode == "PA" else "RGB")
        elif im.mode not in ("L", "LA", "RGB", "RGBA", "CMYK"):
            im = im.convert("RGB")
        crop_mode, a = im.mode, np.array(im)
    a = np.ascontiguousarray(_orientation(a, o))
    return Scan(file_path, a, art, crop_mode, meta)


def _png_colour(raw_bytes):
    """gAMA, cHRM, sRGB, cICP: colour information a PNG can have instead of a profile."""
    p, out = 8, []
    while p + 8 <= len(raw_bytes):
        n, name = struct.unpack(">I4s", raw_bytes[p:p + 8])
        if name == b"IDAT":
            break
        if name in (b"gAMA", b"cHRM", b"sRGB", b"cICP"):
            out.append((name, raw_bytes[p + 8:p + 8 + n]))
        p += 12 + n
    return out


def _load_tiff(file_path, page=0) -> Scan:
    import tifffile
    meta = {}
    with tifffile.TiffFile(file_path) as t:
        large = [i for i, q in enumerate(t.pages) if not getattr(q, "is_reduced", False)] or [0]
        p = t.pages[large[min(page, len(large) - 1)]]
        meta["num_pages"] = len(large)
        if len(large) > 1:
            meta["part"] = True
        photo = p.photometric.name
        meta["compression_name"] = p.compression.name
        meta["predictor"] = int(getattr(p, "predictor", 1) or 1) != 1
        tag = p.tags.get(34675)
        if tag is not None:
            meta["icc"] = bytes(tag.value)
        try:
            xr, yr = p.tags["XResolution"].value, p.tags["YResolution"].value
            meta["tiff_res"] = ((int(xr[0]), int(xr[1])), (int(yr[0]), int(yr[1])))
            u = p.tags.get("ResolutionUnit")
            meta["tiff_unit"] = int(u.value) if u is not None else 2
        except (KeyError, TypeError, IndexError):
            pass
        ot = p.tags.get("Orientation")
        o = int(ot.value) if ot is not None else 1
        if photo == "PALETTE":
            im = Image.open(file_path)
            im.seek(p.index)
            a = np.array(im.convert("RGB"))
            photo = "RGB"
        else:
            a = p.asarray()
        if a.ndim == 3 and p.planarconfig.name == "SEPARATE" and a.shape[0] <= 4:
            a = np.moveaxis(a, 0, -1)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    if a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"TIFF with bit depth {a.dtype} is not supported")
    if photo == "MINISWHITE":
        a = np.iinfo(a.dtype).max - a
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 2:
        crop_mode = "L"
    elif photo == "SEPARATED":
        crop_mode, a = "CMYK", a[..., :4]
    else:
        crop_mode = {2: "LA", 3: "RGB"}.get(a.shape[2], "RGBA")
        a = a[..., :4]
    if o != 1:
        meta["oriented"] = True
        if o in (5, 6, 7, 8) and "tiff_res" in meta:
            meta["tiff_res"] = meta["tiff_res"][::-1]
    return Scan(file_path, np.ascontiguousarray(_orientation(a, o)), "tiff", crop_mode, meta)


# ---------------------------------------------------------------- Geometry

@dataclass
class Frame:
    """Crop in the original: centre, size, angle (degrees, clockwise)."""
    cx: float
    cy: float
    w: float
    h: float
    angle: float = 0.0

    def axes(self):
        r = math.radians(self.angle)
        return np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])

    def corners(self):
        u, v = self.axes()
        c = np.array([self.cx, self.cy])
        return [c + sx * u * self.w / 2 + sy * v * self.h / 2
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


@dataclass
class Detection:
    """A detected object. The three boxes (x0,y0,x1,y1) lie in the rotated system around (cx,cy)."""
    cx: float
    cy: float
    angle: float
    inner_box: tuple
    edge: tuple
    outer_box: tuple
    round_shape: bool = False
    confidence: float = 1.0
    bg: tuple | None = None    # background colour in the values of the original
    sheet: bool = False        # merged from several flush images
    spine: bool = False      # only the spine of a sleeve standing upright
    margin: int = 0              # width of the scanner's own frame in the scan
    form: bool = False         # not a rectangle (flaps, die cuts)

    def frame(self, crop_mode, trim=2, margin=15):
        if crop_mode == "full_bleed":
            x0, y0, x1, y1 = self.inner_box
            d = trim
            x0, y0, x1, y1 = x0 + d, y0 + d, x1 - d, y1 - d
        elif crop_mode == "background":
            x0, y0, x1, y1 = self.outer_box
            x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
        else:
            x0, y0, x1, y1 = self.edge
        r = Frame(0, 0, max(8, x1 - x0), max(8, y1 - y0), self.angle)
        u, v = r.axes()
        m = np.array([self.cx, self.cy]) + u * (x0 + x1) / 2 + v * (y0 + y1) / 2
        r.cx, r.cy = float(m[0]), float(m[1])
        return r


def detection_from_frame(r: Frame, bg=None) -> Detection:
    k = (-r.w / 2, -r.h / 2, r.w / 2, r.h / 2)
    return Detection(r.cx, r.cy, r.angle, k, k, k, False, 1.0, bg)


# ---------------------------------------------------------------- Detection

def _background(lab, preset):
    """Most frequent colour at the border = scanner lid (even if the object touches the border)."""
    h, w = lab.shape[:2]
    b = max(2, round(0.008 * max(h, w)))
    ring = np.zeros((h, w), bool)
    ring[:b] = ring[-b:] = True
    ring[:, :b] = ring[:, -b:] = True
    px = lab[ring].astype(np.float32)
    cand = px
    if preset == "brightness":
        cand = px[px[:, 0] > 165]
    elif preset == "dark":
        cand = px[px[:, 0] < 100]
    if len(cand) < 0.02 * len(px):
        return None
    q = (cand // 8).astype(np.int32)
    code = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, n = np.unique(code, return_counts=True)
    c = np.median(cand[code == vals[n.argmax()]], axis=0)
    for _ in range(3):
        near = cand[np.linalg.norm(cand - c, axis=1) < 14]
        if len(near):
            c = np.median(near, axis=0)
    d = np.linalg.norm(px - c, axis=1)
    inside = d < 14
    return c, float(np.median(d[inside])) if inside.any() else 1.0, float(inside.mean()), ring


def _robust_line(t, d, tol):
    """Straight line d = a·t + b through the majority of the points (RANSAC + least squares)."""
    rng = np.random.default_rng(1)
    n, best_item = len(t), None
    for _ in range(120):
        i, j = rng.integers(0, n, 2)
        if abs(t[i] - t[j]) < (t[-1] - t[0]) * 0.2:
            continue
        a = (d[j] - d[i]) / (t[j] - t[i])
        inside = np.abs(d - (a * t + d[i] - a * t[i])) < tol
        if best_item is None or inside.sum() > best_item.sum():
            best_item = inside
    if best_item is None or best_item.sum() < 8:
        return None
    for _ in range(3):
        a, b = np.polyfit(t[best_item], d[best_item], 1)
        new = np.abs(d - (a * t + b)) < tol
        if new.sum() < 8:
            break
        best_item = new
    return a, b, best_item


def _strip(rgb, m, along, outer_box, length, depth, n, bg_rgb):
    """Strip of the image across the edge; row 0 is outside."""
    k = length / (n - 1)
    height_ = 2 * depth + 1
    M = np.array([[along[0] * k, -outer_box[0], m[0] - along[0] * length / 2 + outer_box[0] * depth],
                  [along[1] * k, -outer_box[1], m[1] - along[1] * length / 2 + outer_box[1] * depth]], np.float64)
    return cv2.warpAffine(rgb, M, (n, height_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(x) for x in bg_rgb))


def _lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)


def _first_edge(diff, thr):
    """Per column the first row from outside from which 3 pixels are above the threshold (-1: none)."""
    o = diff > thr
    o3 = o[:-2] & o[1:-1] & o[2:]
    z = o3.argmax(axis=0)
    return np.where(o3.any(axis=0), z, -1)


def _refine(rgb, box, bg_lab, bg_rgb, thr):
    """Measure the edges again in the full image. box = cv2 minAreaRect in original pixels."""
    (cx, cy), (w, h), win = box
    while win > 45:
        win, w, h = win - 90, h, w
    while win <= -45:
        win, w, h = win + 90, h, w
    H, W = rgb.shape[:2]
    c = np.array([cx, cy])
    large = max(w, h)
    depth = int(np.clip(0.02 * large, 14, 160))
    n = 360
    angle, num_pages = win, []
    for runs in range(2):
        r = Frame(cx, cy, w, h, angle)
        u, v = r.axes()
        num_pages = []
        for along, outer_box, L, half in ((v, -u, h, w / 2), (u, -v, w, h / 2),
                                        (v, u, h, w / 2), (u, v, w, h / 2)):
            m = c + outer_box * half
            Ln = L * 0.9
            s = _lab(cv2.GaussianBlur(_strip(rgb, m, along, outer_box, Ln, depth, n, bg_rgb), (3, 3), 0)).astype(np.float32)
            diff = np.linalg.norm(s - bg_lab, axis=2)
            z = _first_edge(diff, thr)
            t = np.linspace(-Ln / 2, Ln / 2, n)
            ok = z > 0
            e = dict(L=L, half=half, support=0.0, margin=False, d=np.array([0.0]), grad=0.0, shadow=np.zeros(1))
            if ok.sum() >= 20:
                d = depth - z[ok].astype(np.float64)     # distance outwards
                lin = _robust_line(t[ok], d, max(2.0, 0.0022 * large))
                if lin:
                    a, b, inside = lin
                    pk = m[None] + along[None] * t[ok][inside, None] + outer_box[None] * d[inside, None]
                    at_border = ((pk[:, 0] < 2.5) | (pk[:, 1] < 2.5) | (pk[:, 0] > W - 3.5) | (pk[:, 1] > H - 3.5)).mean()
                    e.update(support=inside.sum() / n, margin=at_border > 0.5, d=d[inside], grad=a, b=b, t=t[ok][inside],
                             along=along, outer_box=outer_box)
                    e["shadow"] = _shadow(s, diff, z, np.flatnonzero(ok)[inside], bg_lab, large)
            num_pages.append(e)
        if runs == 1:
            break
        w_, g_ = [], []
        for e in num_pages:
            if e["support"] > 0.4 and not e["margin"]:
                # outward gradient -> rotation of the side
                rq = e["along"] + e["outer_box"] * e["grad"]
                a = math.degrees(math.atan2(rq[1], rq[0]))
                a = (a - angle + 45) % 90 - 45
                w_.append(a)
                g_.append(e["support"] * e["L"])
        if w_:
            o = np.argsort(w_)
            ws, gs = np.array(w_)[o], np.array(g_)[o]
            med = ws[np.searchsorted(np.cumsum(gs), gs.sum() / 2)]
            near = np.abs(ws - med) < 0.35
            angle += float((ws[near] * gs[near]).sum() / gs[near].sum())
        elif all(e["margin"] or e["support"] < 0.4 for e in num_pages) and any(e["margin"] for e in num_pages):
            angle = 0.0
    inside, channels, out = [], [], []
    for e in num_pages:
        d = e["d"]
        if e["support"] < 0.25:
            inside.append(e["half"]); channels.append(e["half"]); out.append(e["half"])
        else:
            shadow_w = e["shadow"] if (e["shadow"] > 0).mean() > 0.4 else np.zeros(len(d))
            # side cut slightly askew: go inwards as far as its corners
            endings = min(e["b"] - e["grad"] * e["L"] / 2, e["b"] + e["grad"] * e["L"] / 2)
            inside.append(e["half"] + min(np.percentile(d - shadow_w, 3), endings - np.percentile(shadow_w, 75)))
            channels.append(e["half"] + np.percentile(d - shadow_w, 20))
            out.append(e["half"] + np.percentile(d, 99))
    f = lambda q: (-q[0], -q[1], q[2], q[3])
    st = sorted(e["support"] for e in num_pages)
    return angle, f(inside), f(channels), f(out), float(0.5 * st[0] + 0.5 * np.mean(st))


def _shadow(s, diff, z, columns, bg_lab, large):
    """Width of the shadow between lid and object edge per column (0: none).

    A shadow has the colour of the lid, only darker, and fades softly. The real edge
    behind it is the first hard step.
    """
    lim = int(np.clip(0.012 * large, 8, 60))
    b = np.zeros(len(columns))
    smooth = cv2.blur(s, (5, 1))
    for i, x in enumerate(columns):
        a0 = max(0, z[x] - 1)
        sp = smooth[a0:a0 + lim + 4, x]
        if len(sp) < 8:
            continue
        # Bright sleeve: the shadow is a grey groove, behind it the image gets brighter again
        L = sp[:lim, 0]
        m = int(L.argmin())
        deep = bg_lab[0] - L[m]
        if deep >= 8 and L[m] > 0.5 * bg_lab[0] and np.linalg.norm(sp[:m + 1, 1:] - bg_lab[1:], axis=1).max() < 10:
            upon = sp[m:, 0]
            if upon.max() - L[m] >= 0.5 * deep:
                full = np.flatnonzero(upon >= L[m] + 0.85 * (upon.max() - L[m]))[0]
                b[i] = m + int(full)
                continue
        jump = np.linalg.norm(sp[2:] - sp[:-2], axis=1)
        if jump.max() < 9:
            continue
        k = int((jump >= 0.5 * jump.max()).argmax())
        k += int(jump[k:k + 3].argmax())
        redo_stack = sp[1:k + 1]
        if k < 2 or not len(redo_stack):
            continue
        if np.linalg.norm(redo_stack[:, 1:] - bg_lab[1:], axis=1).max() < 12 and redo_stack[:, 0].max() < bg_lab[0] - 1:
            b[i] = k
    if len(b) >= 5:                 # smooth single outliers
        p = np.pad(b, 3, mode="edge")
        b = np.median(np.lib.stride_tricks.sliding_window_view(p, 7), axis=1)
    da = b[b > 0]                   # a shadow has about the same width along the side, artwork does not
    if len(da) and np.median(np.abs(da - np.median(da))) > 0.3 * np.median(da) + 1.5:
        return np.zeros(len(b))
    return b


def _circle(rgb, c, r, bg_lab, bg_rgb, thr):
    n, depth = 360, int(np.clip(0.05 * r, 14, 140))
    ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rad = r + depth - np.arange(2 * depth + 1)
    mx = (c[0] + np.outer(rad, np.cos(ph))).astype(np.float32)
    my = (c[1] + np.outer(rad, np.sin(ph))).astype(np.float32)
    s = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                  borderValue=tuple(float(x) for x in bg_rgb))
    s = _lab(cv2.GaussianBlur(s, (3, 3), 0)).astype(np.float32)
    diff = np.linalg.norm(s - bg_lab, axis=2)
    z = _first_edge(diff, thr)
    ok = z > 0
    if ok.sum() < 60:
        return c, r, 0.3
    ro = rad[z[ok]] - _shadow(s, diff, z, np.flatnonzero(ok), bg_lab, 2 * r)
    P = np.stack([c[0] + ro * np.cos(ph[ok]), c[1] + ro * np.sin(ph[ok])], 1)
    inside = np.ones(len(P), bool)
    for _ in range(6):
        A = np.c_[2 * P[inside], np.ones(inside.sum())]
        x = np.linalg.lstsq(A, (P[inside] ** 2).sum(1), rcond=None)[0]
        c2, r2 = x[:2], math.sqrt(max(1.0, x[2] + x[0] ** 2 + x[1] ** 2))
        res = np.abs(np.linalg.norm(P - c2, axis=1) - r2)
        new = res < max(2.0, 2.5 * np.median(res))
        if new.sum() < 60:
            break
        inside = new
    if np.linalg.norm(c2 - c) > 0.1 * r or abs(r2 - r) > 0.1 * r:
        return c, r, 0.4
    return c2, r2, float(np.clip(inside.sum() / n * 1.2, 0, 1))


def _scanner_frame(rgb):
    """Width of the plain frame that some scanners put around every scan (0: none)."""
    H, W = rgb.shape[:2]
    kl = min(H, W)
    lim = int(0.05 * kl)
    if lim < 4:
        return 0
    num_pages = (rgb[:lim], rgb[::-1][:lim], rgb[:, :lim].swapaxes(0, 1), rgb[:, ::-1][:, :lim].swapaxes(0, 1))
    margins = [st[:max(2, lim // 25)].reshape(-1, 3).astype(np.float32) for st in num_pages]
    colours = [np.median(x, axis=0) for x in margins]
    colour = np.median(colours, axis=0)
    if max(np.abs(x - colour).max() for x in colours) > 5:       # no common frame
        return 0
    scatter = max(float(np.abs(x - colour).mean()) for x in margins)
    # A digitally added frame is bright and perfectly even, a scanner lid has noise
    if scatter > 0.6 or colour.min() < 200:
        return 0
    tol = 10.0
    br = []
    for st in num_pages:
        same = (np.abs(st.astype(np.float32) - colour).max(axis=2) <= tol).mean(axis=1) > 0.985
        br.append(lim if same.all() else int((~same).argmax()))
    # Everything removed is empty on all four sides; never more than the frame is taken away
    if min(br) == lim or min(br) < 0.004 * kl:
        return 0
    w = min(br)
    # Blurred transition (JPEG): go on until the scan really begins on every side
    finish = min(lim, w + max(4, int(0.015 * kl)))
    for st in num_pages:
        off = np.abs(np.median(st[w:finish], axis=1).astype(np.float32) - colour).max(axis=1)
        if off.max() > 25:
            w = max(w, w + int((off > 0.8 * off.max()).argmax()))
    return int(min(w, finish) + max(2, 0.0025 * kl))


def _object_mask(k, missing=None):
    """Mask of all objects (and missing parts) in a small RGB image.

    Background is wherever nothing changes abruptly.
    """
    kh, kw = k.shape[:2]
    lab = cv2.GaussianBlur(_lab(k), (3, 3), 0).astype(np.float32)
    g = np.sqrt((cv2.Scharr(lab, cv2.CV_32F, 1, 0) ** 2 + cv2.Scharr(lab, cv2.CV_32F, 0, 1) ** 2).sum(axis=2)) / 32
    edge = (g > 5.0).astype(np.uint8)
    if missing is not None:
        edge[cv2.dilate(missing, np.ones((5, 5), np.uint8)) > 0] = 0
    p = 8
    edge = cv2.copyMakeBorder(edge, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contour, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    obj = np.zeros_like(edge)
    for c in contour:
        if cv2.contourArea(c) > 0.0008 * kw * kh:
            cv2.drawContours(obj, [c], -1, 1, -1)
    obj = cv2.dilate(obj, np.ones((3, 3), np.uint8))[p:-p, p:-p]
    if missing is not None:
        obj = np.maximum(obj, cv2.dilate(missing, np.ones((3, 3), np.uint8)))
    return obj


def _inpaint(q, obj):
    """Fill the values under obj from the surroundings: from near to far, ever smoother."""
    kh, kw = obj.shape
    q, n = q.astype(np.float32), (1 - obj).astype(np.float32)
    reason, done = np.zeros_like(q), np.zeros((kh, kw), np.float32)
    for sigma in (4, 12, 36, 110):
        m = cv2.GaussianBlur(n, (0, 0), sigma)
        z = cv2.GaussianBlur(q * n[..., None], (0, 0), sigma).reshape(q.shape) / np.maximum(m, 1e-6)[..., None]
        share = np.clip(m / 0.25, 0, 1) * (1 - done)
        reason += z * share[..., None]
        done += share
    return reason + z * (1 - done)[..., None]


def _level_background(rgb, small):
    """Level an uneven background (for the detection only, never in the result).

    None: it is even enough.
    """
    h, w = small.shape[:2]
    kw = 360
    kh = max(8, round(kw * h / w))
    k = cv2.resize(small, (kw, kh), interpolation=cv2.INTER_AREA)
    obj = _object_mask(k)
    if obj.mean() > 0.8:
        return None
    reason = _inpaint(k, obj)
    free = reason[obj == 0]
    brightness = free.mean(axis=1)
    if np.percentile(brightness, 98) - np.percentile(brightness, 2) < 14:
        return None
    if np.percentile(free.max(axis=1) - free.min(axis=1), 98) > 45:    # Lids are grey, a colour gradient is artwork
        return None
    target = np.median(free, axis=0)
    if brightness.mean() < 60:                                                # black background: do not remove lamp light by levelling
        return None

    def flat(b):
        d = cv2.resize(reason - target, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(b.astype(np.float32) - d, 0, 255).astype(np.uint8)
    return flat


def detect(scan: Scan, sensitivity=1.0, preset="auto", several=True, sheet=True) -> list[Detection]:
    """Find all objects in the scan. Empty list: nothing detected.

    sheet: treat images of the same width that lie close below each other as one sheet.
    """
    rgb = scan.rgb8()
    rw = _scanner_frame(rgb)
    if rw:
        rgb = np.ascontiguousarray(rgb[rw:-rw, rw:-rw])
    H, W = rgb.shape[:2]
    f = min(1.0, 1400 / max(H, W))
    small = cv2.resize(rgb, (max(1, round(W * f)), max(1, round(H * f))), interpolation=cv2.INTER_AREA) if f < 1 else rgb
    flat = _level_background(rgb, small)
    if flat:
        rgb, small = flat(rgb), flat(small)
    lab = _lab(cv2.GaussianBlur(small, (3, 3), 0))
    e = _background(lab, preset)
    if e is None:
        return []
    bg, scatter, _, ring = e
    bg_rgb = cv2.cvtColor(np.uint8([[np.clip(np.round(bg), 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]
    diff = np.linalg.norm(lab.astype(np.float32) - bg, axis=2)
    base_ = max(7.0, 5 * scatter)
    best_one = []
    for factor in (1.0, 0.6, 2.0):
        thr = max(4.0, base_ * factor / max(0.2, sensitivity))
        detections = _search(rgb, diff, thr, f, bg, bg_rgb, several)
        if detections and min(x.confidence for x in detections) >= 0.8:
            best_one = detections
            break
        if len(detections) == len(best_one) == 1 and bg[0] > 200:
            a, b = best_one[0].frame("edge"), detections[0].frame("edge")
            v = a.w * a.h / (b.w * b.h)
            if v > 1.15 and best_one[0].confidence > detections[0].confidence - 0.25:
                continue
            if v < 1 / 1.15 and detections[0].confidence >= 0.4 and detections[0].confidence > best_one[0].confidence - 0.25 and factor < 1:
                best_one = detections
                continue
        if detections and (not best_one or np.mean([x.confidence for x in detections]) > np.mean([x.confidence for x in best_one]) + 0.03):
            best_one = detections
    # Lamp light and the like with an open lid: shapeless and cut off by the border of the scan
    if bg[0] < 100:
        free = [x for x in best_one if not _at_border(x, W, H)]
        best_one = [_spine(rgb, x) for x in (free or best_one)]
    if bg[0] > 200:
        if len(best_one) == 1 and best_one[0].confidence < 0.6 and not best_one[0].round_shape and not best_one[0].form:
            best_one = [_refine_edges(rgb, f, best_one[0])]
        if sheet:
            best_one = _paper_edges(rgb, small, f, best_one)
    for x in best_one:                 # fills the whole scan: is already cropped
        k = x.frame("edge")
        if k.w * k.h > 0.97 * W * H:
            x.confidence = 1.0
    if len(best_one) > 1 and bg[0] > 100:
        best_one = _outline(best_one, _search(rgb, diff, max(4.0, 0.6 * base_ / max(0.2, sensitivity)), f, bg, bg_rgb, True))
    if sheet and len(best_one) > 1:
        best_one = _as_sheet(best_one)
    if len(best_one) == 1 and best_one[0].form and bg[0] > 100:
        # Irregular shape: the soft shadow does not count
        narrow = _search(rgb, diff, max(22.0, 2 * base_), f, bg, bg_rgb, False)
        if narrow:
            a, b = narrow[0].frame("background", margin=0), best_one[0].frame("background", margin=0)
            if a.w * a.h > 0.6 * b.w * b.h:
                best_one = narrow
    bg_native = _bg_native(scan, diff, ring, rw)
    for x in best_one:
        x.bg = bg_native
        x.margin = rw
        x.cx += rw
        x.cy += rw
    return best_one


def _at_border(x, W, H):
    """Cut off by the border of the scan: lamp light, hands, the room behind an open lid."""
    e = np.array(x.frame("background", margin=0).corners())
    t = 0.006 * max(W, H)
    li, whether = e[:, 0].min() < t, e[:, 1].min() < t
    re, uniq = e[:, 0].max() > W - t, e[:, 1].max() > H - t
    if (li and re) or (whether and uniq):
        return True
    return (li or re or whether or uniq) and x.confidence < 0.75


def merge_detections(detections, angle=None):
    """One common frame around several detections."""
    gr = max(detections, key=lambda x: (x.edge[2] - x.edge[0]) * (x.edge[3] - x.edge[1]))
    w = gr.angle if angle is None else angle
    u, v = Frame(0, 0, 1, 1, w).axes()
    c = np.array([gr.cx, gr.cy])
    boxes = []
    for art in ("inner_box", "edge", "outer_box"):
        m = {"inner_box": "full_bleed", "edge": "edge", "outer_box": "background"}[art]
        p = np.array([q for x in detections for q in x.frame(m, 0, 0).corners()]) - c
        a, b = p @ u, p @ v
        boxes.append((float(a.min()), float(b.min()), float(a.max()), float(b.max())))
    return Detection(gr.cx, gr.cy, w, *boxes, False, min(x.confidence for x in detections), gr.bg)


def _outline(detections, wide):
    """Do several detections belong to one object with a pale outline (3D glasses: two lenses)?"""
    for g in wide:
        if g.confidence < 0.5:
            continue
        k = g.frame("edge")
        u, v = k.axes()

        def contained(x):
            e = np.array(x.frame("edge").corners()) - np.array([k.cx, k.cy])
            return np.abs(e @ u).max() < k.w / 2 + 4 and np.abs(e @ v).max() < k.h / 2 + 4
        crops = [x for x in detections if contained(x)]
        fl = sum((x.edge[2] - x.edge[0]) * (x.edge[3] - x.edge[1]) for x in crops)
        if len(crops) > 1 and k.w * k.h < 6 * fl:
            detections = [g] + [x for x in detections if not any(x is t for t in crops)]
    return detections


def _as_sheet(detections):
    detections = list(detections)
    i = 0
    while i < len(detections):
        j = i + 1
        while j < len(detections):
            a, b = detections[i], detections[j]
            if not a.round_shape and not b.round_shape and abs(a.angle - b.angle) < 1.2 and _row(a, b):
                detections[i] = merge_detections([a, b])
                detections[i].sheet = True
                detections.pop(j)
                j = i + 1
            else:
                j += 1
        i += 1
    return detections


def _row(a, b):
    """Are a and b flush, one below or beside the other with a narrow gap?"""
    u, v = Frame(0, 0, 1, 1, a.angle).axes()
    def box_(x):
        p = np.array(x.frame("edge").corners())
        s, t = p @ u, p @ v
        return s.min(), t.min(), s.max(), t.max()
    A, B = box_(a), box_(b)
    for q, l in ((0, 1), (1, 0)):
        breadth = max(A[q + 2] - A[q], B[q + 2] - B[q])
        gap = max(A[l], B[l]) - min(A[l + 2], B[l + 2])
        if (abs(A[q] - B[q]) < 0.05 * breadth and abs(A[q + 2] - B[q + 2]) < 0.05 * breadth
                and -0.02 * breadth < gap < 0.08 * breadth):
            return True
    return False


def _measure_sheet(rgb, centre, hw, hh, win, f):
    """Measure faint paper edges in the full image: angle and distance of the four sides."""
    grey = rgb.min(axis=2)
    off, support = [hw, hh, hw, hh], [0.0] * 4
    for runs in range(2):
        u, v = Frame(0, 0, 1, 1, win).axes()
        slope, weights = [], []
        depth = int(round((14 if runs == 0 else 7) / f))
        for i, (along, outer_box, L) in enumerate(((v, -u, 2 * hh), (u, -v, 2 * hw), (v, u, 2 * hh), (u, v, 2 * hw))):
            Ln = 0.94 * L
            s = _strip(grey, centre + outer_box * off[i], along, outer_box, Ln, depth, 720, (255,)).astype(np.float32)
            p = s.reshape(s.shape[0], 24, 30).mean(axis=2)
            p = cv2.GaussianBlur(p, (1, 0 * 2 + 5), 0)
            k = max(2, int(round(1.2 / f)))
            d = np.zeros_like(p)
            d[k:-k] = np.abs(p[2 * k:] - p[:-2 * k])
            middle = np.zeros_like(p)                      # shadow line: darker than both sides
            middle[k:-k] = np.minimum(p[2 * k:], p[:-2 * k]) - p[k:-k]
            st = np.maximum(np.clip(middle, 0, 12), 0.6 * np.clip(d, 0, 12))
            z = st.argmax(axis=0)
            good = st.max(axis=0) > 0.45
            if good.sum() < 8:
                continue
            t = (np.linspace(-Ln / 2, Ln / 2, 24))[good]
            lin = _robust_line(t, (depth - z[good]).astype(np.float64), max(1.5, 1.5 / f))
            if not lin or lin[2].sum() < 8:
                continue
            a, b, inside = lin
            rq = along + outer_box * a
            w = math.degrees(math.atan2(rq[1], rq[0]))
            slope.append((w - win + 45) % 90 - 45)
            weights.append(inside.sum() * L * min(4.0, float(np.median(st.max(axis=0)[good][inside]))))
            off[i] += b
            support[i] = inside.sum() / 24
        if slope:
            o = np.argsort(slope)
            ns, gs = np.array(slope)[o], np.array(weights)[o]
            win += float(ns[np.searchsorted(np.cumsum(gs), gs.sum() / 2)])
    return win, off, support


def _refine_edges(rgb, f, x):
    """Confirm an uncertain but rectangular sheet by its faint edges."""
    k = x.frame("edge")
    win, off, st = _measure_sheet(rgb, np.array([k.cx, k.cy]), k.w / 2, k.h / 2, k.angle, f)
    if sorted(st)[1] < 0.55 or abs(win - k.angle) > 1.5:
        return x
    if max(abs(off[0] - k.w / 2), abs(off[2] - k.w / 2), abs(off[1] - k.h / 2), abs(off[3] - k.h / 2)) > 16 / f:
        return x
    z = lambda q: (-off[0] + q, -off[1] + q, off[2] - q, off[3] - q)
    return Detection(k.cx, k.cy, win, z(3 / f), z(1.5 / f), z(-1 / f), False, float(0.4 + 0.5 * np.mean(st)), x.bg)


def _spine(rgb, x):
    """Sleeve standing upright under an open lid: only the sharp, bright strip at the edge is meant.

    Sign: towards one side the object gets steadily darker (away from the glass).
    """
    k = x.frame("edge")
    a = cv2.cvtColor(cut(rgb, k, 0, (0, 0, 0)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if min(a.shape) < 40 or max(a.shape) > 12 * min(a.shape):
        # a single narrow strip on a black background is the spine itself
        if max(a.shape) > 12 * min(a.shape):
            x.spine, x.confidence = True, max(x.confidence, 0.7)
            across = a.shape[0] > a.shape[1]
            brightness = np.median(a, axis=0 if across else 1)
            da = np.flatnonzero(brightness > 0.3 * brightness.max())        # remove the blurred dark edge
            if len(da) > 3:
                x0, y0, x1, y1 = x.edge
                n = len(brightness)
                if across:
                    x0, x1 = x0 + (x1 - x0) * da[0] / n, x0 + (x1 - x0) * (da[-1] + 1) / n
                else:
                    y0, y1 = y0 + (y1 - y0) * da[0] / n, y0 + (y1 - y0) * (da[-1] + 1) / n
                x.inner_box = x.edge = x.outer_box = (x0, y0, x1, y1)
        return x
    for q, b in enumerate((a, a[::-1], a.T, a.T[::-1])):      # top, bottom, left, right
        n = b.shape[0]
        brightness = np.percentile(b[:, b.shape[1] // 12:-(b.shape[1] // 12)], 92, axis=1)
        v = [brightness[int(n * p):int(n * (p + 0.2))].max() for p in (0, 0.2, 0.4, 0.6, 0.8)]
        if v[0] < 60 or v[4] > 0.45 * v[0] or any(v[i + 1] > v[i] * 1.03 for i in range(4)):
            continue
        m = np.median(b, axis=1)
        sp = m[:max(3, int(0.06 * n))].max()
        i0 = int((m > 0.8 * sp).argmax())
        below_ = np.flatnonzero(m[i0:int(0.5 * n)] < 0.6 * sp)
        finish = i0 + int(below_[0]) if len(below_) else int((brightness < 0.85 * brightness.max()).argmax())
        if finish < 8:
            continue
        x0, y0, x1, y1 = -k.w / 2, -k.h / 2, k.w / 2, k.h / 2
        s = max(1, 0.03 * finish)
        box_ = [(x0, y0, x1, y0 + finish - s), (x0, y1 - finish + s, x1, y1), (x0, y0, x0 + finish - s, y1), (x1 - finish + s, y0, x1, y1)][q]
        return Detection(k.cx, k.cy, x.angle, box_, box_, box_, False, 0.7, x.bg, False, True)
    return x


def _paper_edges(rgb, small, f, detections, free=False):
    """White paper on a white lid: look for faint but straight edges along the whole sheet."""
    g = cv2.GaussianBlur(small.min(axis=2).astype(np.float32), (0, 0), 0.9)
    h, w = g.shape
    M0 = np.array([w / 2, h / 2])
    # Hide the print: only the paper edge in the bright area is wanted
    printed = (np.median(g) - g > 14).astype(np.uint8)
    printed = cv2.dilate(cv2.morphologyEx(printed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((13, 13), np.uint8))
    if printed.mean() > 0.8:
        return detections
    free0 = (1 - printed).astype(np.float32)
    content = [] if free else [np.array(x.frame("edge").corners()) * f - M0 for x in detections]

    def nothing():
        # If the print itself was only guessed, it must not limit the search for the sheet
        if not free and detections and max(x.confidence for x in detections) < 0.6:
            return _paper_edges(rgb, small, f, detections, True)
        return detections

    def rate_(win):
        r = math.radians(win)
        co, si = math.cos(r), math.sin(r)
        M = np.array([[co, -si, M0[0] - co * M0[0] + si * M0[1]], [si, co, M0[1] - si * M0[0] - co * M0[1]]])
        R = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        F = cv2.warpAffine(free0, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        layers = []
        for rotated in (False, True):
            Q, fr = (R.T, F.T) if rotated else (R, F)
            Q, fr = np.ascontiguousarray(Q), np.ascontiguousarray(fr)
            d = np.zeros_like(Q)
            d[:, 2:-2] = Q[:, 4:] - Q[:, :-4]
            d = cv2.blur(np.clip(d, -12, 12) * fr, (1, 61))
            noise = np.median(np.abs(d[::3, ::3][fr[::3, ::3] > 0])) * 1.48
            st = (np.abs(d) > max(0.25, 3 * noise)).astype(np.uint8)
            st = cv2.dilate(st, np.ones((1, 3), np.uint8)).astype(np.float32)
            margin = max(4, round(0.012 * max(h, w)))
            st[:, :margin] = st[:, -margin:] = 0
            S = st.sum(axis=0)
            pk = []
            S2 = S.copy()
            for _ in range(16):
                x = int(S2.argmax())
                if S2[x] < 0.12 * Q.shape[0]:
                    break
                pk.append(x)
                S2[max(0, x - 5):x + 6] = 0
            layers.append((sorted(pk), np.vstack([np.zeros((1, Q.shape[1]), np.float32), np.cumsum(st, axis=0)]),
                          np.vstack([np.zeros((1, Q.shape[1]), np.float32), np.cumsum(np.minimum(np.abs(d), 8), axis=0)]),
                          cv2.integral(Q * fr, sdepth=cv2.CV_64F), cv2.integral(fr, sdepth=cv2.CV_64F)))
        (xs, CX, DX, IX, FX), (ys, CY, DY, IY, FY) = layers
        if len(xs) < 2 or len(ys) < 2:
            return None
        turned_on = None
        if content:
            # only the largest object has to fit into the sheet; dust and foreign objects may lie outside
            p = content[0] @ np.array([[co, -si], [si, co]]) + M0
            turned_on = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()

        memo = {}

        def page(C, x, a, b):
            k = (C is CX, x, a, b)
            if k not in memo:
                memo[k] = page_(C, x, a, b)
            return memo[k]

        def page_(C, x, a, b):
            L = b - a
            m = max(6, int(0.12 * L))
            i = (C[b, x] - C[a, x]) / L
            o1, o2 = max(0, a - m - 8), max(0, a - 8)
            o3, o4 = min(len(C) - 1, b + 8), min(len(C) - 1, b + m + 8)
            out = (C[o2, x] - C[o1, x] + C[o4, x] - C[o3, x]) / max(1, o2 - o1 + o4 - o3)
            # At the corners the edge has to reach right to the end
            e = max(8, int(0.1 * L))
            corner = min(C[a + e, x] - C[a, x], C[b, x] - C[b - e, x]) / e
            return i - 0.7 * out, corner, i

        def level(I, N, x, a, b, inner_box):
            """Brightness directly inside minus outside the edge (paper against lid)."""
            def average(p, q):
                p, q = max(0, p), min(I.shape[1] - 1, q)
                n = N[b, q] - N[a, q] - N[b, p] + N[a, p] if q > p else 0
                return (I[b, q] - I[a, q] - I[b, p] + I[a, p]) / n if n > 0.2 * (b - a) * 9 else None
            li, re = average(x - 13, x - 4), average(x + 5, x + 14)
            if li is None or re is None:
                return 0.0
            return float(np.clip((re - li) * inner_box, -0.6, 0.6))
        best = None
        for i, x0 in enumerate(xs):
            for x1 in xs[i + 1:]:
                if x1 - x0 < 0.12 * w or (turned_on and (x0 > turned_on[0] + 6 or x1 < turned_on[2] - 6)):
                    continue
                for j, y0 in enumerate(ys):
                    for y1 in ys[j + 1:]:
                        if y1 - y0 < 0.1 * h or (turned_on and (y0 > turned_on[1] + 6 or y1 < turned_on[3] - 6)):
                            continue
                        qe = [page(CX, x0, y0, y1), page(CX, x1, y0, y1), page(CY, y0, x0, x1), page(CY, y1, x0, x1)]
                        q = [z[0] for z in qe]
                        if min(q) < 0.12:
                            continue
                        corners = sorted(z[1] for z in qe)[1:]
                        levels = [level(IX, FX, x0, y0, y1, 1), level(IX, FX, x1, y0, y1, -1),
                                  level(IY, FY, y0, x0, x1, 1), level(IY, FY, y1, x0, x1, -1)]
                        brightness = sum(levels)
                        val = sum(q) / 4 + 0.7 * min(q) + 0.35 * abs(brightness) + 0.8 * sum(corners) / 3
                        # The clearest edges must not end before the corner
                        val -= 3 * (1 - min(1, sum(sorted((z[2] for z in qe), reverse=True)[:2]) / 2))
                        # Only at the right angle are clear edges sharp as well
                        val += 0.07 * ((DX[y1, x0] - DX[y0, x0] + DX[y1, x1] - DX[y0, x1]) / (y1 - y0)
                                        + (DY[x1, y0] - DY[x0, y0] + DY[x1, y1] - DY[x0, y1]) / (x1 - x0))
                        if best is None or val > best[0]:
                            best = (val, min(q), sum(q) / 4, win, x0, y0, x1, y1, levels, sorted(q)[1])
        return best
    # If the print is strongly tilted, so is the sheet
    centre0 = 0.0
    if detections and detections[0].confidence >= 0.6 and not detections[0].round_shape and abs(detections[0].angle) > 4:
        centre0 = round(detections[0].angle * 2) / 2
    coarse = [b for b in (rate_(x) for x in np.arange(-6, 6.01, 0.5) + centre0) if b]
    if not coarse:
        return nothing()
    m = max(coarse)[3]
    b = max(x for x in (rate_(q) for q in np.arange(m - 0.5, m + 0.51, 0.1)) if x)
    val, mn, mi, win, x0, y0, x1, y1, levels, second = b
    # For guessed content three clear edges or brighter paper all around are enough; the result counts as uncertain
    guessed = not detections or max(x.confidence for x in detections) < 0.6
    tight = mn < 0.3 or mi < 0.55
    if tight and not (guessed and mn >= 0.15 and (second >= 0.5 or mi > 0.45 and min(levels) > 0.05 and sum(levels) > 1.5)):
        return nothing()
    r = math.radians(win)
    B = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    centre = (B @ (np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - M0) + M0) / f
    hw, hh = (x1 - x0) / 2 / f, (y1 - y0) / 2 / f
    win, off, _ = _measure_sheet(rgb, centre, hw, hh, float(win), f)
    fl = 4 * hw * hh
    contained, rest = [], []
    u, v = Frame(0, 0, 1, 1, win).axes()
    for x in detections:
        c = x.frame("edge")
        d = np.array([c.cx, c.cy]) - centre
        (contained if abs(d @ u) < hw and abs(d @ v) < hh else rest).append(x)
    if contained and max(c.w * c.h for c in (x.frame("edge") for x in contained)) > 0.93 * fl:
        return detections           # already found correctly
    # A cleanly detected object is only replaced if brighter paper is visible all around it.
    # Otherwise the line would only be the halo around the object.
    if contained and min(x.confidence for x in contained) >= 0.85 and (min(levels) < 0.05 or sum(levels) < 1.0):
        return detections
    k = lambda z: (-off[0] + z, -off[1] + z, off[2] - z, off[3] - z)
    new = Detection(float(centre[0]), float(centre[1]), float(win), k(3 / f), k(1.5 / f), k(-1 / f), False, 0.55 if tight else float(min(1, mi + 0.15)), sheet=len(contained) > 1)
    return [new] + [x for x in rest if x.confidence >= 0.6]


def _bg_native(scan, diff, ring, rw=0):
    ys, xs = np.nonzero(ring & (diff < 12))
    if not len(ys):
        return None
    k = (scan.arr.shape[0] - 2 * rw) / diff.shape[0]
    y = np.minimum((ys * k).astype(int) + rw, scan.arr.shape[0] - 1)
    x = np.minimum((xs * k).astype(int) + rw, scan.arr.shape[1] - 1)
    p = scan.arr[y, x]
    m = np.median(p, axis=0)
    return tuple(float(v) for v in np.atleast_1d(m))


def _search(rgb, diff, thr, f, bg, bg_rgb, several):
    H, W = diff.shape
    g = max(H, W)
    mask = (diff > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Pad the border, so that closing does not glue objects to the border
    k = max(3, round(0.009 * g)) | 1
    p = k + 2
    gm = cv2.copyMakeBorder(mask, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    gm = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[p:-p, p:-p]
    contour, _ = cv2.findContours(gm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hulls = [cv2.convexHull(c) for c in contour]
    hulls = [h for h in hulls if cv2.contourArea(h) > 0.0004 * H * W]
    if not hulls:
        return []
    hulls = _merge_hulls(hulls)
    every = np.concatenate(hulls)
    hulls.sort(key=cv2.contourArea, reverse=True)
    def slim(h):
        a, b = sorted(cv2.minAreaRect(h)[1])
        return b > 0.2 * min(H, W) and a > 3 and b > 12 * a

    def border_strip(h):       # dark line at the border of the scan (edge of the lid)
        x, y, w, hh = cv2.boundingRect(h)
        t = 0.02 * g
        return (hh < t and (y < 3 or y + hh > H - 3)) or (w < t and (x < 3 or x + w > W - 3))
    hulls = [h for h in hulls if not border_strip(h)]
    if not hulls:
        return []
    every = np.concatenate(hulls)
    largest = cv2.contourArea(hulls[0])
    if largest < 0.01 * H * W:
        hulls = [h for h in hulls if slim(h)]
    good, weak = [], []
    for h in hulls:
        fl = cv2.contourArea(h)
        if fl < max(0.012 * H * W, 0.04 * largest) and not (bg[0] < 100 and slim(h)):
            continue
        x = _object(rgb, h, fl, f, bg, bg_rgb, thr)
        if x:
            (good if x.confidence >= 0.6 else weak).append((fl, x))
    if good:
        large = max(a for a, _ in good)
        good += [(a, x) for a, x in weak if a > 0.25 * large]
        good.sort(key=lambda q: -q[0])
        detections = [x for _, x in good]
        return detections if several else detections[:1]
    if bg[0] < 100 and weak:      # dark background: keep the parts separate, lamp light is dropped later
        weak.sort(key=lambda q: -q[0])
        return [x for _, x in weak]
    # nothing definite: everything together as one object, marked as uncertain
    h = cv2.convexHull(every)
    x = _object(rgb, h, cv2.contourArea(h), f, bg, bg_rgb, thr)
    return [x] if x else []


def _merge_hulls(hs):
    """Merge hulls that lie inside each other or overlap clearly."""
    hs = list(hs)
    i = 0
    while i < len(hs):
        j = i + 1
        while j < len(hs):
            a, b = hs[i].astype(np.float32), hs[j].astype(np.float32)
            s, _ = cv2.intersectConvexConvex(a, b)
            if s > 0.3 * min(cv2.contourArea(a), cv2.contourArea(b)):
                hs[i] = cv2.convexHull(np.concatenate([hs[i], hs[j]]))
                hs.pop(j)
                j = i + 1
            else:
                j += 1
        i += 1
    return hs


def _object(rgb, h, fl, f, bg, bg_rgb, thr):
    (cx, cy), r = cv2.minEnclosingCircle(h)
    box = cv2.minAreaRect(h)
    bw, bh = box[1]
    if min(bw, bh) < 6:
        return None
    if fl / (math.pi * r * r) > 0.93 and max(bw, bh) / min(bw, bh) < 1.06:
        c, rr, s = _circle(rgb, np.array([cx / f, cy / f]), r / f, bg, bg_rgb, thr)
        k = (-rr, -rr, rr, rr)
        return Detection(float(c[0]), float(c[1]), 0.0, k, k, k, True, s)
    full = ((box[0][0] / f, box[0][1] / f), (bw / f, bh / f), box[2])
    w, inside, channels, out, s = _refine(rgb, full, bg, bg_rgb, thr)
    fill_ = fl / (bw * bh)
    if fill_ < 0.9:            # not a rectangle: flaps, die cuts, irregular shape
        s = min(s, 0.55)
        # hull in the rotated system, so that nothing is cut off
        u, v = Frame(0, 0, 1, 1, w).axes()
        q = h[:, 0, :] / f - np.array(full[0])
        a, b = q @ u, q @ v
        out = (min(out[0], a.min()), min(out[1], b.min()), max(out[2], a.max()), max(out[3], b.max()))
    return Detection(full[0][0], full[0][1], w, inside, channels, out, False, float(s), form=fill_ < 0.9)


# ---------------------------------------------------------------- Cropping

def redact(arr, crop_mode, areas):
    """Overwrite areas for good. areas: list of (Frame, "black" | "white" | "surroundings").

    Runs on the unrotated original before every other step: after that no pixel of the area
    can find its way into the result, not even through the smoothing of a rotation.
    """
    if not areas:
        return arr
    full = np.iinfo(arr.dtype).max
    every = np.zeros(arr.shape[:2], np.uint8)
    masks = []
    for r, filling in areas:
        m = np.zeros(arr.shape[:2], np.uint8)
        g = Frame(r.cx, r.cy, r.w + 2, r.h + 2, r.angle)      # 1 extra pixel per side
        cv2.fillConvexPoly(m, np.round(np.array(g.corners()) - 0.5).astype(np.int32), 1)
        masks.append((m, filling))
        every |= m
    out = arr.copy()
    for m, filling in masks:
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        if filling == "surroundings":
            y0, y1 = max(0, ys.min() - 14), ys.max() + 15
            x0, x1 = max(0, xs.min() - 14), xs.max() + 15
            t, al = m[y0:y1, x0:x1], every[y0:y1, x0:x1]
            ring = (cv2.dilate(t, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(al, np.ones((7, 7), np.uint8)) == 0)
            px = arr[y0:y1, x0:x1][ring]
            val = np.median(px, axis=0) if len(px) else full
        else:
            val = 0 if filling == "black" else full
            if crop_mode == "CMYK":
                val = np.array([0, 0, 0, full]) if filling == "black" else 0
        if crop_mode in ("LA", "RGBA") and filling != "surroundings":
            val = np.array([val] * (arr.shape[2] - 1) + [full])
        out[m > 0] = np.round(val).astype(arr.dtype)
    return out


def cut(arr, r: Frame, quarters=0, bg=None, margin=0, corners="surroundings", crop_mode=None):
    """Crop from the original. Without a rotation the pixels are copied unchanged.

    What lies outside the scan (or within the scanner frame of width margin) is filled.
    corners: "surroundings" (continues the background) | "white" | "black"
    """
    H, W = arr.shape[:2]
    w, h = max(1, int(round(r.w))), max(1, int(round(r.h)))
    full = r.angle % 360
    if min(full % 90, 90 - full % 90) < 0.005:           # straight: no resampling
        q = int(round(full / 90)) % 4
        bw, bh = (w, h) if q % 2 == 0 else (h, w)
        x0, y0 = int(round(r.cx - bw / 2)), int(round(r.cy - bh / 2))
        x1, y1 = x0 + bw, y0 + bh
        a = arr[max(0, y0):max(0, min(H, y1)), max(0, x0):max(0, min(W, x1))]
        if a.size == 0:
            raise ValueError("The crop lies outside the scan")
        missing = None
        if x0 < margin or y0 < margin or x1 > W - margin or y1 > H - margin:
            missing = np.ones((bh, bw), np.uint8)
            missing[max(0, margin - y0):max(0, H - margin - y0), max(0, margin - x0):max(0, W - margin - x0)] = 0
            b = np.zeros((bh, bw) + a.shape[2:], a.dtype)
            oy, ox = max(0, -y0), max(0, -x0)
            b[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
            a = b
            missing = np.ascontiguousarray(np.rot90(missing, q))
        a = np.rot90(a, q)
    else:
        if max(w, h) >= 32767 or max(W, H) >= 32767:
            raise ValueError("The image is too large to rotate (more than 32766 pixels)")
        u, v = r.axes()
        # Pixel centres: output (0,0) lies half a pixel inside the corner
        p0 = np.array([r.cx, r.cy]) - u * w / 2 - v * h / 2 + 0.5 * (u + v) - 0.5
        M = np.array([[u[0], v[0], p0[0]], [u[1], v[1], p0[1]]])
        # The outermost pixel is continued, otherwise fill colour mixes into edges at the border
        a = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        e = np.array(r.corners())
        missing = None
        if e.min() < margin - 1 or e[:, 0].max() > W - margin + 1 or e[:, 1].max() > H - margin + 1:
            m = np.zeros((H, W), np.uint8)
            m[margin:H - margin, margin:W - margin] = 255
            m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
            missing = (m == 0).astype(np.uint8)
            if margin:                 # otherwise the smoothing would pull in the scanner frame
                missing = cv2.dilate(missing, np.ones((7, 7), np.uint8))
    a = np.ascontiguousarray(a)
    if missing is not None and missing.any():
        a = _fill_corners(a, missing, bg, corners, crop_mode)
    return np.ascontiguousarray(np.rot90(a, -quarters))


def missing_share(r: Frame, W, H, margin=0):
    """Which part of the crop lies outside the scan? (0 ... 1)"""
    contained = np.float32([[margin, margin], [W - margin, margin], [W - margin, H - margin], [margin, H - margin]])
    fl, _ = cv2.intersectConvexConvex(np.float32(r.corners()), contained)
    return float(np.clip(1 - fl / max(1.0, r.w * r.h), 0, 1))


def _fill_corners(a, missing, bg, art, crop_mode):
    full = np.iinfo(a.dtype).max
    channels = 1 if a.ndim == 2 else a.shape[2]
    crop_mode = crop_mode or {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[channels]
    white = {"CMYK": [0, 0, 0, 0]}.get(crop_mode, [full] * channels)
    black = {"CMYK": [0, 0, 0, full], "RGBA": [0, 0, 0, full], "LA": [0, full]}.get(crop_mode, [0] * channels)
    m = missing > 0
    out = a.copy()

    def fixed(colour):
        out[m] = np.array(colour[:channels]).round().astype(a.dtype) if a.ndim == 3 else a.dtype.type(round(colour[0]))
        return out
    if art in ("white", "black"):
        return fixed(white if art == "white" else black)
    h, w = a.shape[:2]
    f = min(1.0, 420 / max(h, w))
    g = (max(8, round(w * f)), max(8, round(h * f)))
    b3 = a.reshape(h, w, channels)
    # Give missing parts a neutral value before scaling down, so that nothing bleeds into the margin
    coarse = np.median(b3[~m][::97], axis=0) if (~m).any() else np.array(white)
    full_owner = b3.copy()
    full_owner[m] = coarse.round().astype(a.dtype)
    k = cv2.resize(full_owner, g, interpolation=cv2.INTER_AREA).reshape(g[1], g[0], channels)
    fk = (cv2.resize(missing.astype(np.float32), g, interpolation=cv2.INTER_AREA) > 0.02).astype(np.uint8)
    obj = _object_mask(to_rgb8(np.ascontiguousarray(k if channels > 1 else k[..., 0]), crop_mode), fk)
    if (obj == 0).mean() < 0.01:                # no background visible in the crop
        return fixed(bg if bg is not None else white)
    reason = cv2.resize(_inpaint(k, obj), (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, channels)
    # Imitate the fine grain of the real background, otherwise the area looks pasted on
    free = cv2.erode(cv2.resize(1 - obj, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
    grain = 0.0
    if free.sum() > 500:
        grain = float(min(np.median(np.abs(b3[free][:, 0].astype(np.float32) - reason[free][:, 0])) * 1.48, 0.02 * full))
    ys, xs = np.nonzero(m)
    rng_ = np.random.default_rng(0).normal(0, grain, len(ys)).astype(np.float32) if grain else 0.0
    new = reason[ys, xs]
    colour_channel = channels - 1 if crop_mode in ("LA", "RGBA") else channels
    new[:, :colour_channel] += np.reshape(rng_, (-1, 1)) if grain else 0.0
    if crop_mode in ("LA", "RGBA"):
        new[:, -1] = full
    outliers = out.reshape(h, w, channels)
    outliers[ys, xs] = np.clip(np.round(new), 0, full).astype(a.dtype)
    return outliers.reshape(a.shape)


# ---------------------------------------------------------------- Saving

def is_unchanged(scan, r, quarters):
    W, H = scan.dims
    return (not scan.meta.get("part") and quarters % 4 == 0 and abs(r.angle) < 0.005 and round(r.w) == W and round(r.h) == H
            and round(r.cx - r.w / 2) == 0 and round(r.cy - r.h / 2) == 0 and not scan.meta.get("oriented"))


def save_crop(scan: Scan, r: Frame, quarters, target, bg=None, jpeg="original", areas=(), art="original", margin=0,
              corners="surroundings", colour=None):
    """Writes the result as a new file. An existing file is never overwritten."""
    if os.path.exists(target):
        raise FileExistsError(target)
    tmp = target + ".part"
    try:
        if areas:
            # Leave out EXIF: it can hold a thumbnail of the scan before the redaction
            meta = {k: v for k, v in scan.meta.items() if k != "exif"}
            scan = Scan(scan.file_path, redact(scan.arr, scan.crop_mode, areas), scan.art, scan.crop_mode, meta)
        same = art in ("original", scan.art)
        if not areas and same and not colour_active(colour) and is_unchanged(scan, r, quarters):
            shutil.copy2(scan.file_path, tmp)
        else:
            a = cut(scan.arr, r, quarters, bg, margin, corners, scan.crop_mode)
            a = apply_colour(a, scan.crop_mode, colour)
            if scan.crop_mode in ("RGB", "RGBA") and isinstance(colour, list) and any("matrix" in x for x in colour):
                # The colours are sRGB now, the old description would be wrong
                from PIL import ImageCms
                meta = {k: v for k, v in scan.meta.items() if k != "colour"}
                meta["icc"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
                scan = Scan(scan.file_path, scan.arr, scan.art, scan.crop_mode, meta)
            if not same:
                scan, a = _convert(scan, a, art)
            _write(scan, a, tmp, quarters, jpeg)
        os.rename(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def dpi(scan):
    """Resolution of the scan, or None if the file has no credible one."""
    m = scan.meta
    if m.get("tiff_res"):
        z, n = m["tiff_res"][0]
        w = z / n * (2.54 if m.get("tiff_unit") == 3 else 1) if n and m.get("tiff_unit") in (2, 3) else 0
    else:
        w = (m.get("dpi") or (0,))[0]
    return float(w) if 99 <= w <= 9600 else None      # 72/96 are placeholders, not a scan resolution


def extension(file_path, art, format="original"):
    """File extension of the result; the spelling of the original (.JPG, .jpeg) stays."""
    target = art if format == "original" else format
    e = os.path.splitext(file_path)[1]
    return e if e.lower() in EXTENSION_BY_KIND[target] else EXTENSION_BY_KIND[target][0]


def _convert(scan, a, art):
    """Convert to another file format without changing the colours."""
    m, crop_mode = scan.meta, scan.crop_mode
    new = {k: m[k] for k in ("icc", "exif") if k in m}
    d = dpi(scan) or (m.get("dpi") or (0,))[0]
    if d:
        new["dpi"] = (d, d)
    if a.dtype == np.uint16 and art in ("jpeg", "webp"):
        a = np.ascontiguousarray(np.round(a / 257.0).astype(np.uint8))
    if crop_mode == "CMYK" and art in ("png", "webp"):
        im = Image.fromarray(np.ascontiguousarray((a // 257).astype(np.uint8) if a.dtype == np.uint16 else a), "CMYK")
        if new.get("icc"):                       # printing colours to sRGB through their own profile
            from PIL import ImageCms
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(new.pop("icc"))),
                                           ImageCms.createProfile("sRGB"), outputMode="RGB")
        a, crop_mode = np.array(im.convert("RGB")), "RGB"
    if crop_mode in ("LA", "RGBA") and art == "jpeg":  # JPEG has no transparency: put it on white
        al = a[..., -1:].astype(np.float32) / 255
        a = np.round(a[..., :-1] * al + 255 * (1 - al)).astype(np.uint8)
        crop_mode = crop_mode[:-1]
        a = a[..., 0] if crop_mode == "L" else a
    if crop_mode == "LA" and art == "webp":
        a, crop_mode = np.dstack([a[..., :1]] * 3 + [a[..., 1:]]), "RGBA"
    if art == "tiff":
        new.update(compression_name="LZW", predictor=True)
        if d:
            new.update(tiff_res=((round(d * 100), 100),) * 2, tiff_unit=2)
    elif art == "webp":
        new["lossless"] = True
        if max(a.shape[:2]) > 16383:
            raise ValueError("The image is too large for WebP (at most 16383 pixels per side)")
    elif art == "jpeg":
        new["is_progressive"] = False
    if m.get("colour") and art == "png":
        new["colour"] = m["colour"]
    return Scan(scan.file_path, np.ascontiguousarray(a), art, crop_mode, new), np.ascontiguousarray(a)


def _write(scan, a, tmp, quarters, jpeg):
    m = scan.meta
    if scan.art == "tiff":
        return _write_tiff(scan, a, tmp, quarters)
    if scan.art == "png" and a.dtype == np.uint16:
        return _write_png16(scan, a, tmp)
    im = Image.fromarray(a, scan.crop_mode) if scan.crop_mode == "CMYK" else Image.fromarray(a)
    opt = {}
    if m.get("icc"):
        opt["icc_profile"] = m["icc"]
    if m.get("dpi"):
        opt["dpi"] = m["dpi"]
    if m.get("exif") and scan.art != "bmp":
        opt["exif"] = m["exif"]
    if scan.art == "jpeg":
        opt["progressive"] = m["is_progressive"]
        opt["optimize"] = True
        if jpeg == "maximum":
            opt.update(quality=100, subsampling=0)
        elif "qtables" not in m:       # came from a lossless format
            opt.update(quality=96, subsampling=0)
        else:                      # the same compression tables as in the original
            opt["qtables"] = m["qtables"]
            if m["sampling"] in (0, 1, 2):
                opt["subsampling"] = m["sampling"]
        im.save(tmp, "JPEG", **opt)
    elif scan.art == "png":
        info = PngImagePlugin.PngInfo()
        for name, payload in m.get("colour", ()):
            info.add(name, payload)
        im.save(tmp, "PNG", compress_level=6, pnginfo=info, **opt)
    elif scan.art == "webp":
        opt.pop("dpi", None)
        if m.get("lossless"):
            im.save(tmp, "WEBP", lossless=True, exact=True, **opt)
        else:
            im.save(tmp, "WEBP", quality=100, method=4, **opt)
    else:
        opt.pop("icc_profile", None)
        im.save(tmp, "BMP", **opt)


def _write_png16(scan, a, tmp):
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA if a.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise ValueError("The PNG could not be written")
    b = buf.tobytes()

    def chunk(name, payload):
        return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", zlib.crc32(name + payload))
    extra = b"".join(chunk(n, d) for n, d in scan.meta.get("colour", ()))
    if scan.meta.get("icc"):
        extra += chunk(b"iCCP", b"ICC\0\0" + zlib.compress(scan.meta["icc"]))
    if scan.meta.get("dpi"):
        x, y = (int(round(v / 0.0254)) for v in scan.meta["dpi"])
        extra += chunk(b"pHYs", struct.pack(">IIB", x, y, 1))
    with open(tmp, "wb") as f:
        f.write(b[:33] + extra + b[33:])


def _write_tiff(scan, a, tmp, quarters):
    import tifffile
    m = scan.meta
    # Lossy or rare compression in a TIFF -> lossless (Deflate)
    comp = {"NONE": None, "LZW": "lzw", "ADOBE_DEFLATE": "adobe_deflate", "DEFLATE": "adobe_deflate",
            "PACKBITS": "packbits", "ZSTD": "zstd"}.get(m["compression_name"], "adobe_deflate")
    opt = dict(compression=comp, metadata=None, software="MBscancrop",
               photometric={"L": "minisblack", "LA": "minisblack", "CMYK": "separated"}.get(scan.crop_mode, "rgb"))
    if comp in ("lzw", "adobe_deflate", "zstd"):
        opt["predictor"] = m["predictor"] or m["compression_name"] not in ("LZW", "ADOBE_DEFLATE", "DEFLATE", "ZSTD")
    if scan.crop_mode in ("LA", "RGBA"):
        opt["extrasamples"] = ["unassalpha"]
    if a.ndim == 3:
        opt["planarconfig"] = "contig"
    if m.get("icc"):
        opt["iccprofile"] = m["icc"]
    if m.get("tiff_res"):
        opt["resolution"] = m["tiff_res"][::-1] if quarters % 2 else m["tiff_res"]
        opt["resolutionunit"] = m.get("tiff_unit", 2)
    tifffile.imwrite(tmp, a, **opt)


# ---------------------------------------------------------------- Naming

_WIN_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.I)


def clean_name(name, length=140):
    """File or folder name that Windows allows."""
    name = name.replace("/", "-").replace("\\", "-").replace("|", "-").replace(":", " -" if ": " in name else "-")
    name = re.sub(r'[<>?*"\x00-\x1f]', lambda x: "'" if x.group() == '"' else "", name)
    name = re.sub(r"\s+", " ", name).strip()[:length].rstrip(" .")
    if _WIN_RESERVED.match(name):
        name = "_" + name
    return name


def fill_pattern(pattern, vals):
    """Fill in the placeholders; empty ones disappear together with their brackets and dashes."""
    empty = "\x01"
    s = re.sub(r"\{(\w+)\}", lambda m: str(vals.get(m.group(1), "")).strip() or empty, pattern)
    s = re.sub(r"[(\[{]\s*" + empty + r"(\s*[,;–-]?\s*" + empty + r")*\s*[)\]}]", empty, s)
    s = re.sub(r"\s*[-–,;_]\s*(?=" + empty + r")|(?<=" + empty + r")\s*[-–,;_]\s*", " ", s)
    s = s.replace(empty, "")
    return re.sub(r"\s+", " ", s).strip(" ,;")


def guess_types(base_name, round_shape=False):
    """Suggest types from the file name of the scan; round objects are media."""
    n = os.path.splitext(os.path.basename(base_name))[0].lower()
    t = []
    for type_name, w in (("Front", r"front|vorne|vorderseite"), ("Back", r"back|hinten|rückseite|rueckseite"),
                   ("Booklet", r"booklet|heft"), ("Medium", r"medium|disc|disk|tape|kassette|\bcds?\b"),
                   ("Tray", r"tray|inlay"), ("Obi", r"\bobi\b"), ("Spine", r"spine|rücken|ruecken"),
                   ("Liner", r"liner|innenhülle"), ("Sticker", r"sticker|aufkleber"),
                   ("Poster", r"poster"), ("Matrix/Runout", r"matrix|runout"), ("Panel", r"panel")):
        if re.search(w, n.replace("_", " ")):
            t.append(type_name)
    if round_shape and "Medium" not in t:
        t = [x for x in t if x == "Matrix/Runout"]
        t.insert(0, "Medium")
    return t
