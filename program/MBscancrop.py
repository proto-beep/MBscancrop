# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "PySide6-Essentials==6.10.1",
#   "numpy==2.2.6",
#   "opencv-python-headless==4.12.0.88",
#   "pillow==12.0.0",
#   "tifffile==2025.10.16",
#   "imagecodecs==2025.11.11",
#   "pypdfium2==5.16.0",
# ]
# ///
"""MBscancrop - crop, straighten and name scans of music releases for MusicBrainz."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request

import numpy as np
from PySide6.QtCore import (QObject, QPointF, QRectF, QRunnable, QSize, QStandardPaths, Qt, QThreadPool,
                            QTimer, QUrl, Signal)
from PySide6.QtGui import (QAction, QBrush, QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter,
                           QPainterPath, QPen, QPixmap, QPolygonF, QShortcut)
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QSplitter, QTabWidget, QVBoxLayout,
                               QWidget)

import scan_core as core
import scanner_profile as charts
from scan_core import Frame

VERSION = "1.5.0"
MODES = [("full_bleed", "Full bleed (no margin)"), ("edge", "Exactly at the edge"),
        ("background", "With background"), ("manual", "Set by hand")]
DEFAULTS = dict(crop_mode="full_bleed", trim_mm=0.1, margin_mm=1.3, media_bg=True, several=True, sensitivity=100, lid="auto",
                jpeg="original", format="original", corners="surroundings", file_name="{no} {types} ({comment})",
                folder="{artist} - {title} ({year}) [{catno}]", target="", originals=False, open_after=True,
                last_folder="", auto_ratio=False, overview=True, profile="")
PREVIEW_SIZE = 2200
COLOUR_SLIDERS = [("warmth", "Cold – Warm", -100), ("tint", "Green – Magenta", -100), ("brightness", "Brightness", -100),
              ("contrast", "Contrast", -100), ("saturation", "Saturation", -100),
              ("black", "Deeper black", 0), ("white", "Brighter white", 0)]
TYPE_KEYS = {str((i + 1) % 10): t for i, t in enumerate(
    ["Front", "Back", "Booklet", "Medium", "Tray", "Obi", "Spine", "Liner", "Sticker", "Other"])}
YELLOW, BLUE = QColor("#f0b000"), QColor("#2f9bff")


def settings_path():
    d = os.environ.get("MBSCANCROP_CONFIG") or QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "settings.json")


def session_path():
    return os.path.join(os.path.dirname(settings_path()), "session.json")


def profiles_path():
    return os.path.join(os.path.dirname(settings_path()), "scanner profiles.json")


def load_profiles():
    """{name: {"steps": [chart correction and/or slider settings]}}"""
    try:
        with open(profiles_path(), encoding="utf-8") as f:
            d = json.load(f)
        return {n: p for n, p in d.items() if isinstance(p.get("steps"), list)}
    except (OSError, ValueError, AttributeError):
        return {}


def save_profiles():
    with open(profiles_path() + ".new", "w", encoding="utf-8") as f:
        json.dump(PROFILES, f, ensure_ascii=False, indent=1)
    os.replace(profiles_path() + ".new", profiles_path())


PROFILES = {}


def fmt_number(x):
    return f"{x:.1f}".replace(".0", "")


def format_text(f):
    _, name, b, h, _ = f
    if b < 10:
        return name
    return f"{name} – " + (f"Ø {fmt_number(b)} mm" if h == 0 else f"{fmt_number(b)} × {fmt_number(h)} mm")


def qimage(rgb):
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()


# ---------------------------------------------------------------- Data

class ScanItem:
    """A scan in the list. Only a reduced view stays in memory."""
    def __init__(self, file_path, page=0, start_=1):
        self.file_path, self.page, self.name = file_path, page, os.path.basename(file_path)
        self.stem = os.path.splitext(self.name)[0]
        if start_ > 1:
            self.name += f" – page {page + 1}"
            self.stem += f" S{page + 1}"
        self.art, self.pxmm = "jpeg", 300 / 25.4      # pixels per millimetre
        self.small = None          # core.Scan, reduced
        self.qsmall = None
        self.dims = (1, 1)
        self.hint = ""
        self.error_text = ""
        self.done = False
        self.sheet = True          # treat flush images as one sheet
        self.areas = []         # redacted areas: (Frame, filling), in pixels of the original
        self._covered = None
        self.crop_mode = "RGB"         # colour model of the scan
        self.has_dpi = False        # only then are the millimetres right
        self.restored = None         # crops from a saved session
        self.again = False       # is being detected again
        self.profile = ""        # name of the scanner profile
        self.icc = ""            # name of the colour profile within the file
        self._profiled = (None, None)

    def steps(self):
        """Colour steps of the scanner profile, as far as this scan allows them."""
        if self.crop_mode == "CMYK":
            return []
        grey = self.crop_mode in ("L", "LA")
        out = []
        for x in PROFILES.get(self.profile, {}).get("steps", []):
            if grey and "matrix" in x:
                continue
            out.append(dict(x, neutral=None, warmth=0, tint=0, saturation=0) if grey else x)
        return [x for x in out if core.colour_active(x)]

    def profiled(self):
        """Reduced view with the scanner profile (without redactions)."""
        steps = self.steps()
        if not steps:
            return self.small.arr
        key = json.dumps(steps)
        if self._profiled[0] != key:
            self._profiled = (key, core.apply_colour(self.small.arr, "RGB", steps))
        return self._profiled[1]

    def covered(self):
        """Reduced view with the redacted areas."""
        if not self.areas:
            return self.small.arr
        if self._covered is None:
            k = self.small.arr.shape[1] / self.dims[0]
            self._covered = core.redact(self.small.arr, "RGB", [
                (Frame(f.cx * k, f.cy * k, f.w * k, f.h * k, f.angle), a) for f, a in self.areas])
        return self._covered


class Crop:
    def __init__(self, scan_item, detection, types=(), frame=None):
        self.scan_item, self.detection = scan_item, detection
        self.crop_mode = None if frame is None else "manual"   # None: default from the settings
        self.trim = self.margin = None
        self.corners = None                                    # None: default from the settings
        self.frame = frame
        self.quarters = 0
        self.types = list(types)
        self.comment = ""
        self.included = True
        self.ratio = None           # aspect ratio; 0: free, None: default from the settings
        self.ratio_name = ""
        self.ratio_extend = None    # True: add background instead of cutting, None: depends on the margin
        self.loss = 0.0         # share that the ratio cuts off
        self.colour = None          # see core.COLOUR_NEUTRAL

    FIELDS = ("crop_mode", "trim", "margin", "corners", "quarters", "types", "comment", "included", "ratio", "ratio_name",
              "ratio_extend", "colour")

    def state(self):
        """Everything that can be changed about this crop, as plain data."""
        d = {k: getattr(self, k) for k in self.FIELDS}
        return dict(d, types=list(self.types), colour=dict(self.colour) if self.colour else None,
                    detection=dict(vars(self.detection)), frame=dict(vars(self.frame)))

    @classmethod
    def from_state(cls, scan_item, d):
        t = cls(scan_item, core.Detection(**d["detection"]))
        t.frame = Frame(**d["frame"])
        for k in cls.FIELDS:
            setattr(t, k, d[k])
        t.types, t.colour = list(d["types"]), dict(d["colour"]) if d["colour"] else None
        return t

    def millimetres(self):
        """Measured size of the object in the scan (without margin), or None without a reliable resolution."""
        if not self.scan_item.has_dpi:
            return None
        k = self.scan_item.pxmm
        if self.crop_mode == "manual":
            return self.frame.w / k, self.frame.h / k
        f = self.detection.frame("edge")
        return f.w / k, f.h / k

    def recognised(self):
        m = self.millimetres()
        return core.matching_formats(*m, self.detection.round_shape) if m else []

    def effective_ratio(self, e):
        if self.ratio is not None:
            return self.ratio
        if e["auto_ratio"] and self.crop_mode != "manual":
            for _, _, b, h, _ in self.recognised()[:1]:
                return b / h if h else 1.0
        return 0

    def fit_to_ratio(self, v, e):
        """Brings the frame to the ratio and remembers how much is lost."""
        self.loss = 0.0
        if v:
            before = self.frame
            go_on = self.effective_mode(e) == "background" if self.ratio_extend is None else self.ratio_extend
            self.frame = core.to_ratio(before, v, go_on)
            self.loss = max(0.0, 1 - self.frame.w * self.frame.h / (before.w * before.h))

    def effective_colour(self):
        """All colour steps for this crop: scanner profile, then its own settings. None: colours as in the scan.

        Only what the scan allows: greyscale has no hue, CMYK stays untouched.
        """
        return self.scan_item.steps() + self.own_steps() or None

    def own_steps(self):
        f = self.colour
        if not f or self.scan_item.crop_mode == "CMYK":
            return []
        if self.scan_item.crop_mode in ("L", "LA"):
            f = dict(f, neutral=None, warmth=0, tint=0, saturation=0)
        return [f] if core.colour_active(f) else []

    def effective_mode(self, e):
        if self.crop_mode:
            return self.crop_mode
        medium = self.detection.round_shape or "Medium" in self.types or "Matrix/Runout" in self.types
        if (medium and e["media_bg"]) or self.detection.round_shape:
            return "background"
        if self.detection.confidence < 0.8 and not self.detection.spine:      # shape without a clear rectangle: do not cut anything off
            return "background"
        return e["crop_mode"]

    def compute(self, e):
        m = self.effective_mode(e)
        if m != "manual":
            k = self.scan_item.pxmm
            self.frame = self.detection.frame(m, k * (e["trim_mm"] if self.trim is None else self.trim),
                                           k * (e["margin_mm"] if self.margin is None else self.margin))
            self.fit_to_ratio(self.effective_ratio(e), e)

    def scan_border(self):
        """Width of the scanner frame that must not get into the image (0 if the whole scan is chosen)."""
        W, H = self.scan_item.dims
        r = self.frame
        return 0 if r.w >= W - 2 and r.h >= H - 2 else self.detection.margin

    def by_hand(self):
        self.crop_mode = "manual"

    def rotate_to(self, w, e):
        w = (w + 180) % 360 - 180
        self.detection.angle = w
        if self.crop_mode == "manual":
            self.frame.angle = w
        self.compute(e)


# ---------------------------------------------------------------- Background jobs

class Signals(QObject):
    done = Signal(object)
    error_text = Signal(str)
    history_step = Signal(int, str)


class Job(QRunnable):
    pending = set()

    def __init__(self, f, *a):
        super().__init__()
        self.f, self.a, self.s = f, a, Signals()
        self.setAutoDelete(False)
        Job.pending.add(self)

    def run(self):
        try:
            r = self.f(*self.a)
        except Exception as ex:
            traceback.print_exc()
            self._send(self.s.error_text, f"{ex}" or type(ex).__name__)
        else:
            self._send(self.s.done, r)

    def _send(self, sig, val):
        try:
            sig.emit(val)
        except RuntimeError:      # window already closed
            pass


def load_and_detect(file_path, page, e, sheet=True, do_detect=True):
    s = core.load_scan(file_path, page)
    f = [] if not do_detect else core.detect(s, e["sensitivity"] / 100, e["lid"], e["several"], sheet)
    W, H = s.dims
    small = core.Scan(file_path, s.rgb8(PREVIEW_SIZE), s.art, "RGB")
    return (W, H), small, f, s.art, core.dpi(s), s.crop_mode, core.icc_name(s)


def fetch_release(mbid):
    url = f"https://musicbrainz.org/ws/2/release/{mbid}?inc=artist-credits+labels+media&fmt=json"
    rq = urllib.request.Request(url, headers={"User-Agent": f"MBscancrop/{VERSION} ( https://musicbrainz.org/release/{mbid} )",
                                              "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(rq, timeout=20) as r:
                return release_fields(json.load(r))
        except urllib.error.HTTPError as ex:
            if ex.code == 404:
                raise ValueError("MusicBrainz does not have this release.")
            if ex.code != 503 or attempt == 2:
                raise ValueError(f"MusicBrainz answers with error {ex.code}.")
            time.sleep(1.5)
        except (urllib.error.URLError, TimeoutError):
            raise ValueError("MusicBrainz cannot be reached. Please check the internet connection.")


def release_fields(d):
    def unique_(l):
        return ", ".join(dict.fromkeys(x for x in l if x))
    li = d.get("label-info") or []
    cat = unique_(x.get("catalog-number") for x in li)
    fm = [m.get("format") or "" for m in d.get("media") or []]
    return dict(mbid=d["id"], title=d.get("title") or "",
                artist="".join(a["name"] + (a.get("joinphrase") or "") for a in d.get("artist-credit") or []),
                date=d.get("date") or "", country=d.get("country") or "",
                label=unique_((x.get("label") or {}).get("name") for x in li),
                catno="" if cat == "[none]" else cat, barcode=d.get("barcode") or "",
                format=" + ".join((f"{fm.count(x)}×" if fm.count(x) > 1 else "") + x for x in dict.fromkeys(fm) if x))


def free_name(folder, name, extension):
    p, i = os.path.join(folder, name + extension), 2
    while os.path.exists(p):
        p = os.path.join(folder, f"{name} [{i}]{extension}")
        i += 1
    return p


def save_all(jobs, folder, jpeg, format, originals, report):
    """jobs: list of (path, page, redacted areas, [(Frame, quarters, bg, name, margin, corners, colour)])"""
    os.makedirs(folder, exist_ok=True)
    done, error_text, n = [], [], 0
    redacted, copied = {p for p, _, f, _ in jobs if f}, set()
    for file_path, page, areas, crops in jobs:
        try:
            s = core.load_scan(file_path, page)
        except Exception as ex:
            error_text.append(f"{os.path.basename(file_path)}: {ex}")
            continue
        for r, quarters, bg, name, margin, corners, colour in crops:
            try:
                target = free_name(folder, name, core.extension(file_path, s.art, format))
                core.save_crop(s, r, quarters, target, bg, jpeg, areas, format, margin, corners, colour)
                done.append(target)
            except Exception as ex:
                traceback.print_exc()
                error_text.append(f"{name}: {ex}")
            n += 1
            report(n, name)
        if not originals or file_path in copied:
            continue
        copied.add(file_path)
        if file_path in redacted:
            error_text.append(f"{os.path.basename(file_path)} was not copied to “Originals”, because something in it is redacted. "
                          "Your original is unchanged in its place.")
        else:
            try:
                o = os.path.join(folder, "Originals")
                os.makedirs(o, exist_ok=True)
                st, en = os.path.splitext(os.path.basename(file_path))
                shutil.copy2(file_path, free_name(o, st, en))
            except OSError as ex:
                error_text.append(f"Copy of {os.path.basename(file_path)}: {ex}")
    return folder, done, error_text


# ---------------------------------------------------------------- Canvas

class Canvas(QWidget):
    chosen = Signal(object)
    modified = Signal()
    new = Signal(object)
    draw_area = Signal(object)
    remove_area = Signal(int)
    guide = Signal(float)
    tool_finished = Signal()
    point = Signal(object)
    go_on = Signal()

    def __init__(self, e):
        super().__init__()
        self.e = e
        self.scan_item = self.active = None
        self.crops = []
        self.full = None                       # QImage of the original in full resolution
        self.zoom, self.pos0 = 1.0, QPointF(0, 0)
        self.tool = None                   # None | new | guide | black | pipette
        self.colour_hidden = False                # comparison: hide the correction
        self._coloured = (None, None)
        self.result = False
        self.drag = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(420, 320)
        self.fitted = True

    def show_crop(self, scan_item, crops, active):
        transitions = scan_item is not self.scan_item
        self.scan_item, self.crops, self.active = scan_item, crops, active
        if transitions:
            self.full = None
            self.fit_view()
        self.update()

    def fit_view(self):
        if self.scan_item and self.scan_item.done:
            W, H = self.scan_item.dims
            self.zoom = min((self.width() - 60) / W, (self.height() - 60) / H)
            self.pos0 = QPointF((self.width() - W * self.zoom) / 2, (self.height() - H * self.zoom) / 2)
        self.fitted = True
        self.update()

    def resizeEvent(self, ev):
        if self.fitted:
            self.fit_view()

    def to_screen(self, p):
        return QPointF(self.pos0.x() + p[0] * self.zoom, self.pos0.y() + p[1] * self.zoom)

    def to_scan(self, q):
        return np.array([(q.x() - self.pos0.x()) / self.zoom, (q.y() - self.pos0.y()) / self.zoom])

    def handles(self, r):
        u, v = r.axes()
        c = np.array([r.cx, r.cy])
        g = {(sx, sy): self.to_screen(c + u * sx * r.w / 2 + v * sy * r.h / 2)
             for sx in (-1, 0, 1) for sy in (-1, 0, 1) if (sx, sy) != (0, 0)}
        o = g[(0, -1)]
        g["rotate"] = QPointF(o.x() - v[0] * 30, o.y() - v[1] * 30)
        return g

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#3a3d41"))
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        if not self.scan_item:
            p.setPen(QColor("#d8d8d8"))
            p.drawText(self.rect(), Qt.AlignCenter, "Drag scans or a folder here\nor choose “Open folder” above")
            return
        if not self.scan_item.done:
            p.setPen(QColor("#d8d8d8"))
            p.drawText(self.rect(), Qt.AlignCenter, self.scan_item.error_text or "Reading the scan …")
            return
        if self.result and self.active:
            return self._paint_result(p)
        W, H = self.scan_item.dims
        target = QRectF(self.pos0.x(), self.pos0.y(), W * self.zoom, H * self.zoom)
        k = self.scan_item.qsmall.width() / W
        if self.full is not None and self.zoom > k * 0.9:
            a, b = self.to_scan(QPointF(0, 0)), self.to_scan(QPointF(self.width(), self.height()))
            a, b = np.maximum(np.floor(a), 0), np.minimum(np.ceil(b), [W, H])
            if (b > a).all():
                s = self.to_screen(a)
                if self.zoom >= 3:
                    p.setRenderHint(QPainter.SmoothPixmapTransform, False)
                p.drawImage(QRectF(s.x(), s.y(), (b[0] - a[0]) * self.zoom, (b[1] - a[1]) * self.zoom), self.full,
                            QRectF(a[0], a[1], b[0] - a[0], b[1] - a[1]))
        else:
            p.drawImage(target, self.scan_item.qsmall, QRectF(self.scan_item.qsmall.rect()))
        self._paint_colour(p)
        for f, art in self.scan_item.areas:
            p.setPen(QPen(YELLOW, 1.2))
            p.setBrush({"black": QColor("black"), "white": QColor("white")}.get(art) or QColor(*self._surroundings(f)))
            p.drawPolygon(QPolygonF([self.to_screen(x) for x in f.corners()]))
        if self.active:
            f = QPainterPath()
            f.addRect(QRectF(self.rect()))
            i = QPainterPath()
            i.addPolygon(QPolygonF([self.to_screen(x) for x in self.active.frame.corners()]))
            p.fillPath(f.subtracted(i), QColor(0, 0, 0, 105))
        for t in self.crops:
            if t is not self.active:
                p.setPen(QPen(QColor(255, 255, 255, 190), 1.4, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(QPolygonF([self.to_screen(x) for x in t.frame.corners()]))
        if self.active:
            g = self.handles(self.active.frame)
            p.setPen(QPen(BLUE, 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(QPolygonF([self.to_screen(x) for x in self.active.frame.corners()]))
            if self.drag and self.drag[0] == "rotate":         # grid as a help while rotating
                p.setPen(QPen(QColor(47, 155, 255, 150), 1))
                e = [np.array(x) for x in self.active.frame.corners()]
                for i in range(1, 8):
                    t = i / 8
                    p.drawLine(self.to_screen(e[0] + (e[1] - e[0]) * t), self.to_screen(e[3] + (e[2] - e[3]) * t))
                    p.drawLine(self.to_screen(e[0] + (e[3] - e[0]) * t), self.to_screen(e[1] + (e[2] - e[1]) * t))
                p.setPen(QPen(BLUE, 1.6))
            p.drawLine(g[(0, -1)], g["rotate"])
            p.setBrush(QBrush(QColor("white")))
            for n, q in g.items():
                if n == "rotate":
                    p.drawEllipse(q, 7, 7)
                else:
                    p.drawRect(QRectF(q.x() - 4.5, q.y() - 4.5, 9, 9))
        if self.drag and self.drag[0] == "guide":
            p.setPen(QPen(YELLOW, 2))
            p.drawLine(self.drag[1], self.drag[2])
        if self.drag and self.drag[0] in ("new", "black"):
            r = self._new_frame()
            if r:
                p.setPen(QPen(YELLOW, 2))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(QPolygonF([self.to_screen(x) for x in r.corners()]))
        self._hint(p, {"pipette": "Click a spot that should be white or neutral grey (Esc: cancel)",
                          "new": "Draw a new crop (Esc: cancel)",
                          "black": "Draw an area to make unreadable · a click on an area removes it (Esc: done)",
                          "guide": "Draw a line along an edge or a line of text that should be straight (Esc: cancel)"
                          }.get(self.tool) or self.scan_item.hint)

    def _paint_colour(self, p):
        """Show the chosen crop in the scan with its colour correction."""
        f = self.active and not self.colour_hidden and self.active.effective_colour()
        if not f:
            return
        W, H = self.scan_item.dims
        e = np.array(self.active.frame.corners())
        a, b = self.to_scan(QPointF(0, 0)), self.to_scan(QPointF(self.width(), self.height()))
        x0, y0 = (int(q) for q in np.maximum(np.floor(np.maximum(a, e.min(axis=0))), 0))
        x1, y1 = (int(q) for q in np.minimum(np.ceil(np.minimum(b, e.max(axis=0))), [W, H]))
        if x1 <= x0 or y1 <= y0:
            return
        i = QPainterPath()
        i.addPolygon(QPolygonF([self.to_screen(x) for x in e]))
        p.save()
        p.setClipPath(i)
        if self.full is not None and self.zoom >= 1:
            q = self.full.copy(x0, y0, x1 - x0, y1 - y0).convertToFormat(QImage.Format_RGB888)
            z = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
            q = qimage(np.ascontiguousarray(core.apply_colour(z.reshape(q.height(), q.width(), 3), "RGB", f)))
            s = self.to_screen((x0, y0))
            p.drawImage(QRectF(s.x(), s.y(), (x1 - x0) * self.zoom, (y1 - y0) * self.zoom), q, QRectF(q.rect()))
        else:
            a = self.scan_item.profiled()
            own = self.active.own_steps()
            n = max(1, int(a.shape[1] / (W * self.zoom * self.devicePixelRatioF())))      # not finer than visible
            cache_key = (id(self.scan_item), n, json.dumps(f))
            if self._coloured[0] != cache_key:
                a = core.cv2.resize(a, None, fx=1 / n, fy=1 / n, interpolation=core.cv2.INTER_AREA) if n > 1 else a
                self._coloured = (cache_key, qimage(np.ascontiguousarray(core.apply_colour(a, "RGB", own))))
            q = self._coloured[1]
            p.drawImage(QRectF(self.pos0.x(), self.pos0.y(), W * self.zoom, H * self.zoom), q, QRectF(q.rect()))
        p.restore()

    def _surroundings(self, f):
        a = self.scan_item.covered()
        k = a.shape[1] / self.scan_item.dims[0]
        y, x = (min(max(0, int(q * k)), n - 1) for q, n in ((f.cy, a.shape[0]), (f.cx, a.shape[1])))
        return [int(v) for v in a[y, x]]

    def _hint(self, p, text):
        if not text:
            return
        f = p.fontMetrics()
        b = min(self.width() - 20, f.horizontalAdvance(text) + 24)
        r = QRectF((self.width() - b) / 2, 8, b, f.height() + 10)
        p.setPen(Qt.NoPen)
        p.setBrush(YELLOW)
        p.drawRoundedRect(r, 5, 5)
        p.setPen(QColor("#1c1c1c"))
        p.drawText(r, Qt.AlignCenter, text)

    def _paint_result(self, p):
        q = result_image(self.active, self.e, self.colour_hidden)
        if q.isNull():
            return
        f = min((self.width() - 40) / q.width(), (self.height() - 40) / q.height())
        w, h = q.width() * f, q.height() * f
        p.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), q, QRectF(q.rect()))

    # --- Mouse
    def _hit(self, pos):
        if self.active:
            for n, q in self.handles(self.active.frame).items():
                if math.hypot(q.x() - pos.x(), q.y() - pos.y()) < 11:
                    return n
            if self._inside(self.active, pos):
                return "inner_box"
        return None

    def _inside(self, t, pos):
        r = t.frame
        u, v = r.axes()
        d = self.to_scan(pos) - np.array([r.cx, r.cy])
        return abs(d @ u) <= r.w / 2 and abs(d @ v) <= r.h / 2

    def mousePressEvent(self, ev):
        if not self.scan_item or not self.scan_item.done or self.result:
            return
        pos = ev.position()
        if ev.button() in (Qt.MiddleButton, Qt.RightButton):
            self.drag = ("move", pos, QPointF(self.pos0))
            return
        if self.tool == "pipette":
            x, y = self.to_scan(pos)
            if 0 <= x < self.scan_item.dims[0] and 0 <= y < self.scan_item.dims[1]:
                self.point.emit((x, y))
                self.tool_finished.emit()
            return
        if self.tool:
            self.drag = (self.tool, pos, pos)
            return
        t = self._hit(pos)
        if t in (None, "inner_box"):
            # The smallest crop under the mouse wins (the front within the double page)
            k = sorted((x for x in self.crops if self._inside(x, pos)), key=lambda x: x.frame.w * x.frame.h)
            if k and k[0] is not self.active:
                self.chosen.emit(k[0])
                return
        if t is None:
            self.drag = ("move", pos, QPointF(self.pos0))
        else:
            r = self.active.frame
            self.drag = (t, pos, Frame(r.cx, r.cy, r.w, r.h, r.angle))

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if not self.drag:
            t = None if self.tool or not self.scan_item or self.result else self._hit(pos)
            if self.tool:
                c = Qt.CrossCursor
            elif t == "rotate":
                c = Qt.PointingHandCursor
            elif t == "inner_box":
                c = Qt.SizeAllCursor
            elif t:
                w = (math.degrees(math.atan2(t[1], t[0])) + self.active.frame.angle) % 180
                c = [Qt.SizeHorCursor, Qt.SizeFDiagCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor][int((w + 22.5) // 45) % 4]
            else:
                c = Qt.ArrowCursor
            self.setCursor(c)
            return
        art, start, before = self.drag
        if art == "move":
            self.pos0 = before + (pos - start)
            self.fitted = False
        elif art in ("guide", "new", "black"):
            self.drag = (art, start, pos)
        elif art == "rotate":
            c = self.to_screen((before.cx, before.cy))
            w = math.degrees(math.atan2(pos.y() - c.y(), pos.x() - c.x())) + 90
            if ev.modifiers() & Qt.ShiftModifier:
                w = round(w / 5) * 5
            self.active.rotate_to(w, self.e)
            self.modified.emit()
        else:
            r = self.active.frame
            u, v = before.axes()
            d = self.to_scan(pos) - self.to_scan(start)
            if art == "inner_box":
                r.cx, r.cy = before.cx + d[0], before.cy + d[1]
            else:
                sx, sy = art
                w = max(8, before.w + sx * (d @ u)) if sx else before.w
                h = max(8, before.h + sy * (d @ v)) if sy else before.h
                if self.active.effective_ratio(self.e) or ev.modifiers() & Qt.ShiftModifier:    # keep the ratio
                    a = before.w / before.h
                    if not sx or (sy and abs(h - before.h) * a > abs(w - before.w)):
                        w = h * a
                    else:
                        h = w / a
                m = np.array([before.cx, before.cy]) + u * sx * (w - before.w) / 2 + v * sy * (h - before.h) / 2
                r.w, r.h, r.cx, r.cy = w, h, float(m[0]), float(m[1])
            self.active.by_hand()
            self.modified.emit()
        self.update()

    def _new_frame(self):
        _, a, b = self.drag
        a, b = self.to_scan(a), self.to_scan(b)
        r = Frame(0, 0, 0, 0, self.active.frame.angle if self.active else 0.0)
        u, v = r.axes()
        r.w, r.h = abs((b - a) @ u), abs((b - a) @ v)
        r.cx, r.cy = (float(x) for x in (a + b) / 2)
        return r if min(r.w, r.h) >= 8 else None

    def mouseReleaseEvent(self, ev):
        z, self.drag = self.drag, None
        if z and z[0] == "guide" and math.hypot(z[2].x() - z[1].x(), z[2].y() - z[1].y()) > 15:
            self.guide.emit(math.degrees(math.atan2(z[2].y() - z[1].y(), z[2].x() - z[1].x())))
            self.tool_finished.emit()
        elif z and z[0] == "black":
            q = self.to_scan(z[2])
            self.drag = z
            r = self._new_frame()
            self.drag = None
            if r and math.hypot(z[2].x() - z[1].x(), z[2].y() - z[1].y()) > 5:
                self.draw_area.emit(r)
            else:
                for i in reversed(range(len(self.scan_item.areas))):
                    f = self.scan_item.areas[i][0]
                    u, v = f.axes()
                    d = q - np.array([f.cx, f.cy])
                    if abs(d @ u) <= f.w / 2 and abs(d @ v) <= f.h / 2:
                        self.remove_area.emit(i)
                        break
        elif z and z[0] == "new":
            self.drag = z
            r = self._new_frame()
            self.drag = None
            if r:
                self.new.emit(r)
                self.tool_finished.emit()
        self.update()

    def wheelEvent(self, ev):
        if not self.scan_item or self.result:
            return
        f = 1.0015 ** ev.angleDelta().y()
        z = min(16.0, max(0.02, self.zoom * f))
        m = ev.position()
        self.pos0 = m - (m - self.pos0) * (z / self.zoom)
        self.zoom = z
        self.fitted = False
        self.update()

    def mouseDoubleClickEvent(self, ev):
        self.fit_view()

    def keyPressEvent(self, ev):
        d = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}.get(ev.key())
        if ev.key() == Qt.Key_Escape:
            self.drag = None
            self.tool_finished.emit()
        elif ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.go_on.emit()
        elif d and self.active:
            s = 10 if ev.modifiers() & Qt.ShiftModifier else 1
            self.active.frame.cx += d[0] * s
            self.active.frame.cy += d[1] * s
            self.active.by_hand()
            self.modified.emit()
        else:
            super().keyPressEvent(ev)


def result_image(t, e, colour_hidden=False, only_profile=False):
    """Compute the result from the small view - fast enough while dragging."""
    b = t.scan_item
    k = b.small.arr.shape[1] / b.dims[0]
    r = t.frame
    a, bg = b.covered(), t.detection.bg
    if bg is not None:
        bg = b.bg8
    try:
        a = core.cut(a, Frame(r.cx * k, r.cy * k, r.w * k, r.h * k, r.angle), t.quarters, bg,
                          math.ceil(t.scan_border() * k), t.corners or e["corners"], "RGB")
        return qimage(np.ascontiguousarray(core.apply_colour(a, "RGB", None if colour_hidden else
                                                         t.scan_item.steps() if only_profile else t.effective_colour())))
    except ValueError:
        return QImage()


class Overview(QDialog):
    """All finished images at a glance, so that mistakes show before saving."""

    def __init__(self, main_window, save_clicked):
        super().__init__(main_window)
        self.setWindowTitle("Overview of the finished images")
        self.target = None
        v = QVBoxLayout(self)
        self.l = QListWidget()
        self.l.setViewMode(QListWidget.IconMode)
        self.l.setResizeMode(QListWidget.Adjust)
        self.l.setMovement(QListWidget.Static)
        self.l.setIconSize(QSize(200, 200))
        self.l.setGridSize(QSize(224, 262))
        self.l.setWordWrap(True)
        self.l.setStyleSheet("QListWidget{background:#4a4e53;color:white}")
        na = main_window.names()
        for t, n in na.items():
            q = result_image(t, main_window.e)
            i = QListWidgetItem()
            if not q.isNull():
                i.setIcon(QIcon(QPixmap.fromImage(q.scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))))
            reason = main_window.concerns(t)
            i.setText(("⚠ " if reason else "") + n + core.extension(t.scan_item.file_path, t.scan_item.art, main_window.e["format"])
                      + (f"\n{reason[0]}" if reason else ""))
            i.setToolTip("\n".join([t.scan_item.name] + reason))
            if reason:
                i.setForeground(QColor("#ffd24a"))
            i.setData(Qt.UserRole, t)
            self.l.addItem(i)
        self.l.itemClicked.connect(self._go_to)
        k = sum(bool(main_window.concerns(t)) for t in na)
        v.addWidget(QLabel(f"<b>{len(na)} images</b>" + (f", {k} of them need a look" if k else "")
                           + ". Click an image to go to it."))
        v.addWidget(self.l)
        h = QHBoxLayout()
        h.addStretch()
        z = QPushButton("Back")
        z.clicked.connect(self.reject)
        h.addWidget(z)
        if save_clicked:
            b = QPushButton("Save these")
            b.setDefault(True)
            b.clicked.connect(self.accept)
            h.addWidget(b)
        v.addLayout(h)
        self.resize(1180, 820)

    def _go_to(self, i):
        self.target = i.data(Qt.UserRole)
        self.reject()


class ChartView(QWidget):
    """Shows the scan of the chart with the measured fields; the four corners can be dragged."""
    moved = Signal()

    def __init__(self):
        super().__init__()
        self.image = self.corners = self.layout_ = self.drag = None
        self.setMinimumSize(520, 380)

    def place(self):
        k = min((self.width() - 20) / self.image.width(), (self.height() - 20) / self.image.height())
        return k * self.scale, QPointF((self.width() - k * self.image.width()) / 2, (self.height() - k * self.image.height()) / 2)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#4a4e53"))
        if self.image is None:
            p.setPen(Qt.white)
            p.drawText(self.rect(), Qt.AlignCenter, "The scan of the chart appears here")
            return
        k, o = self.place()
        p.drawImage(QRectF(o.x(), o.y(), self.image.width() * k / self.scale, self.image.height() * k / self.scale), self.image)
        if self.corners is None:
            return
        cols, rows, patches, _ = self.layout_
        d = 0.225
        q = [(i, x + a, y + b) for i, x, y in patches for a, b in ((-d, -d), (d, -d), (d, d), (-d, d))]
        pts = charts._points(self.corners, (cols, rows), q, 1, 0).reshape(-1, 4, 2) * k
        p.setPen(QPen(QColor(255, 255, 255, 200), 1))
        for f in pts:
            p.drawPolygon(QPolygonF([QPointF(*c) + o for c in f.tolist()]))
        p.setPen(QPen(YELLOW, 2))
        c = [QPointF(*(x * k).tolist()) + o for x in self.corners]
        p.drawPolygon(QPolygonF(c))
        p.setBrush(QBrush(YELLOW))
        for x in c:
            p.drawEllipse(x, 6, 6)
        p.drawText(c[0] + QPointF(8, -8), patches[0][0])

    def mousePressEvent(self, ev):
        if self.corners is None:
            return
        k, o = self.place()
        d = [(QPointF(*(x * k).tolist()) + o - ev.position()).manhattanLength() for x in self.corners]
        self.drag = int(np.argmin(d)) if min(d) < 30 else None

    def mouseMoveEvent(self, ev):
        if self.drag is not None:
            k, o = self.place()
            q = (ev.position() - o) / k
            self.corners[self.drag] = (q.x(), q.y())
            self.update()

    def mouseReleaseEvent(self, _ev):
        if self.drag is not None:
            self.drag = None
            self.moved.emit()


def _find_chart(path, page, ref):
    s = core.load_scan(path, page)
    if s.crop_mode not in ("RGB", "RGBA"):
        raise ValueError("The chart has to be scanned in colour (RGB).")
    corners, layout, q = charts.find_chart(s.rgb8(), ref)
    return s, corners, layout, q, charts.create(s, ref, corners, layout)


class ProfileDialog(QDialog):
    """New scanner profile: from the scan of a colour chart, or by hand from the current settings."""

    def __init__(self, main_window, way):
        super().__init__(main_window)
        self.w = main_window
        self.setWindowTitle("New scanner profile")
        self.scan = self.ref = self.step = self.result_ = None
        self.run = 0
        self.known = charts.built_in()
        v = QVBoxLayout(self)
        f = QFormLayout()
        self.f_name = QLineEdit()
        self.f_name.setPlaceholderText("Name of the scanner or any other name")
        self.f_name.textChanged.connect(self._ready)
        f.addRow("Name", self.f_name)
        self.c_way = QComboBox()
        self.c_way.addItem("From the scan of a colour chart", "chart")
        self.c_way.addItem("By hand, from the settings of the selected image", "hand")
        self.c_way.setCurrentIndex(self.c_way.findData(way))
        self.c_way.currentIndexChanged.connect(self._ready)
        f.addRow("Create", self.c_way)
        v.addLayout(f)
        self.g_chart = QWidget()
        g = QVBoxLayout(self.g_chart)
        g.setContentsMargins(0, 0, 0, 0)
        f = QFormLayout()
        self.c_chart = QComboBox()
        self.c_chart.addItem("Chart with a values file (IT8 and most others)", "")
        for n in self.known:
            self.c_chart.addItem(n, n)
        self.c_chart.currentIndexChanged.connect(self._chart_chosen)
        f.addRow("Chart", self.c_chart)
        self.b_ref = QPushButton("Choose file …")
        self.b_ref.clicked.connect(self._choose_ref)
        self.b_ref.setToolTip("Text file with the true colours, made by the manufacturer for exactly your chart")
        f.addRow("Values file", self.b_ref)
        self.b_scan = QPushButton("Choose file …")
        self.b_scan.clicked.connect(self._choose_scan)
        f.addRow("Scan of the chart", self.b_scan)
        g.addLayout(f)
        t = QLabel("Scan the chart with the same settings as your covers. Automatic exposure, colour restoration and "
                   "sharpening have to be off in the scanner software, otherwise every scan turns out differently.")
        t.setWordWrap(True)
        g.addWidget(t)
        self.view = ChartView()
        self.view.moved.connect(self._measure)
        g.addWidget(self.view, 1)
        v.addWidget(self.g_chart, 1)
        self.t_info = QLabel()
        self.t_info.setWordWrap(True)
        self.t_info.setTextFormat(Qt.RichText)
        v.addWidget(self.t_info)
        h = QHBoxLayout()
        h.addStretch()
        b = QPushButton("Cancel")
        b.clicked.connect(self.reject)
        h.addWidget(b)
        self.b_save = QPushButton("Save profile")
        self.b_save.setDefault(True)
        self.b_save.clicked.connect(self._save)
        h.addWidget(self.b_save)
        v.addLayout(h)
        self.resize(760, 780)
        self.info = ""
        self._ready()

    def _chart_chosen(self, _i=0):
        name = self.c_chart.currentData()
        self.b_ref.setEnabled(not name)
        self.ref = self.known.get(name)
        self.b_ref.setText("Built in" if name else "Choose file …")
        self._search()

    def _choose_ref(self):
        p, _ = QFileDialog.getOpenFileName(self, "Values file of the chart", self.w.e["last_folder"],
                                           "Values files (*.txt *.cie *.it8 *.q60 *.cgats *.csv *.tsv);;All files (*)")
        if p:
            self.set_ref(p)

    def set_ref(self, p):
        self.ref, self.step = None, None
        try:
            self.ref = charts.read_reference(p)
            charts.layouts(self.ref)
            self.b_ref.setText(os.path.basename(p))
        except (OSError, ValueError) as e:
            self.ref = None
            self.b_ref.setText("Choose file …")
            self._say(f"⚠ {e}")
        self._search()

    def _choose_scan(self):
        p, _ = QFileDialog.getOpenFileName(self, "Scan of the chart", self.w.e["last_folder"],
                                           "Images (" + " ".join("*" + x for x in core.EXTENSIONS) + ")")
        if p:
            self.set_scan(p)

    def set_scan(self, p):
        self.scan = p
        self.b_scan.setText(os.path.basename(p))
        self._search()

    def _say(self, text):
        self.info = text
        self._ready()

    def _search(self):
        self.step = None
        self.view.corners = None
        self.view.update()
        self.run += 1
        if not self.ref or not self.scan:
            return self._ready()
        self._say("Looking for the chart … this takes up to half a minute.")
        a, run = Job(_find_chart, self.scan, 0, self.ref), self.run
        a.s.done.connect(lambda r, a=a: (Job.pending.discard(a), self._found(run, r)))
        a.s.error_text.connect(lambda t, a=a: (Job.pending.discard(a), run == self.run and self._say(f"⚠ {t}")))
        self.w.pool.start(a, 5)

    def _found(self, run, r):
        if run != self.run or not self.isVisible():
            return
        self.full, self.view.corners, self.view.layout_, self.match, self.step = r
        small = self.full.rgb8(1400)
        self.view.image, self.view.scale = qimage(np.ascontiguousarray(small)), self.full.dims[0] / small.shape[1]
        self.view.scale = 1 / self.view.scale
        self.view.update()
        self._judge()

    def _measure(self):
        """The corners were dragged."""
        try:
            self.step = charts.create(self.full, self.ref, self.view.corners, self.view.layout_)
            self.match = 1.0
        except (ValueError, np.linalg.LinAlgError) as e:
            self.step = None
            return self._say(f"⚠ {e}")
        self._judge()

    def _judge(self):
        c = self.step
        s = (f"Average difference to the true colours: <b>{c['before']:.1f}</b> before, <b>{c['after']:.1f}</b> with the profile "
             f"({c['patches']} patches; 1 is barely visible).")
        if self.match < 0.85 or c["after"] > 4:
            s += ("<br><span style='color:#b07800'>⚠ That does not fit well. Do the white squares lie within the patches? If not, "
                  "drag the yellow corners. If they do, the values file belongs to another chart, or the scanner software "
                  "changes the colours by itself.</span>")
        elif c["after"] >= c["before"]:
            s += "<br>Your scanner is already as exact as this chart can measure. A profile brings nothing here."
        else:
            s += "<br>The white squares should lie within the patches; otherwise drag the yellow corners."
        if c["clipped"] > 0.02:
            s += ("<br><span style='color:#b07800'>⚠ Some patches are pure white in the scan. Detail is lost there: "
                  "scan a little darker.</span>")
        self._say(s)

    def _ready(self, *_):
        hand = self.c_way.currentData() == "hand"
        self.g_chart.setVisible(not hand)
        t = self.w.active
        ok = t is not None and bool(t.own_steps()) if hand else self.step is not None
        if hand:
            self.t_info.setText("The colour settings of the selected image become the standard for this scanner. "
                                "Best compare the image with the original in daylight." if ok else
                                "⚠ No colour settings yet. Select a typical scan, set the sliders in the tab “Colour” so that it "
                                "looks like the original, then come back here.")
        else:
            self.t_info.setText(self.info)
        self.b_save.setEnabled(ok and bool(self.f_name.text().strip()))

    def _save(self):
        name = self.f_name.text().strip()
        if name in PROFILES and not self.w._ask(f"There is already a profile “{name}”. Replace it?"):
            return
        hand = self.c_way.currentData() == "hand"
        t = self.w.active
        self.result_ = name, (t.scan_item.steps() + t.own_steps()) if hand else [self.step], hand
        self.accept()


# ---------------------------------------------------------------- Window
class Window(QMainWindow):
    CORNERS = [("surroundings", "Continue the background"), ("white", "White"), ("black", "Black")]

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"MBscancrop {VERSION}")
        self.setAcceptDrops(True)
        self.e = dict(DEFAULTS)
        try:
            with open(settings_path(), encoding="utf-8") as f:
                self.e.update({k: v for k, v in json.load(f).items() if k in DEFAULTS and isinstance(v, type(DEFAULTS[k]))})
        except (OSError, ValueError):
            pass
        self.scans, self.crops = [], []
        self.active_scan = self.active = None
        self.release = {}
        self.folder_by_hand = False
        self.saved = True
        self.locked = False
        self.state, self.undo_stack, self.redo_stack = None, [], []
        self.state_timer = QTimer(self)
        self.state_timer.setSingleShot(True)
        self.state_timer.setInterval(500)
        self.state_timer.timeout.connect(self._check_state)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(2)
        self._build()
        self._show_settings()
        self._refresh_all()
        self.state = self._state()

    # --- Layout
    def _button(self, text, f, tooltip_text="", art=QPushButton):
        b = art()
        b.setText(text)
        b.setToolTip(tooltip_text)
        b.clicked.connect(lambda *_: f())
        return b

    def _build(self):
        tb = self.addToolBar("Tools")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)

        def active(text, f, shortcut_key=None, tooltip_text="", included=False):
            a = QAction(text, self)
            if shortcut_key:
                a.setShortcut(QKeySequence(shortcut_key))
                tooltip_text = f"{tooltip_text or text} ({QKeySequence(shortcut_key).toString(QKeySequence.NativeText)})"
            a.setToolTip(tooltip_text or text)
            a.setCheckable(included)
            a.triggered.connect(lambda *_: f())
            tb.addAction(a)
            return a
        active("Open folder", self.open_folder, "Ctrl+O", "Load all images of a folder")
        active("Add images", self.open_images, "Ctrl+Shift+O")
        tb.addSeparator()
        self.a_undo = active("↶", lambda: self.history_step(-1), "Ctrl+Z", "Undo")
        self.a_redo = active("↷", lambda: self.history_step(1), "Ctrl+Y", "Redo")
        tb.addSeparator()
        self.a_new = active("New crop", lambda: self.tool("new"), "Ctrl+N", "Draw another crop in the same scan", True)
        self.a_line = active("Align to line", lambda: self.tool("guide"), "Ctrl+L",
                           "Draw a line that will be exactly horizontal or vertical – good for CDs", True)
        self.a_redact = active("Redact", lambda: self.tool("black"), "Ctrl+B",
                             "Remove a dedication, a number etc. from the saved images for good", True)
        self.a_result = active("Show result", self.toggle_result, "F3", "Switch between the scan and the finished image", True)
        self.a_overview = active("Overview", lambda: self.overview(False), "F4", "See all finished images side by side")
        active("Fit", lambda: self.canvas.fit_view(), "Ctrl+0")
        f = QWidget()
        f.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(f)
        self.a_save = active("Save all", self.save_clicked, "Ctrl+S", "Save all ticked crops")
        w = tb.widgetForAction(self.a_save)
        w.setStyleSheet("QToolButton{background:#ba478f;color:white;font-weight:600;padding:5px 14px;border-radius:4px}"
                        "QToolButton:disabled{background:#8a8a8a;color:#e0e0e0}")

        self.l_scans = QListWidget()
        self.l_scans.setIconSize(QSize(66, 84))
        self.l_scans.setTextElideMode(Qt.ElideLeft)
        self.l_scans.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.l_scans.setSpacing(2)
        self.l_scans.currentRowChanged.connect(self._scan_selected)
        left = QWidget()
        v = QVBoxLayout(left)
        v.setContentsMargins(6, 6, 0, 6)
        v.addWidget(QLabel("<b>Scans</b>"))
        v.addWidget(self.l_scans)
        v.addWidget(self._button("Remove scan from the list", self.remove_scan, "The file itself is not touched"))

        self.canvas = Canvas(self.e)
        self.canvas.chosen.connect(self.select_crop)
        self.canvas.modified.connect(self._changed)
        self.canvas.new.connect(self.new_crop)
        self.canvas.draw_area.connect(self.redact_area)
        self.canvas.remove_area.connect(self.remove_area)
        self.canvas.guide.connect(self.align_to_line)
        self.canvas.point.connect(self.neutral_point)
        self.canvas.go_on.connect(lambda: self._step_crop(1))
        self.canvas.tool_finished.connect(lambda: self.tool(None))
        self.l_crops = QListWidget()
        self.l_crops.setDragDropMode(QAbstractItemView.InternalMove)
        self.l_crops.currentItemChanged.connect(self._crop_selected)
        self.l_crops.itemChanged.connect(lambda *_: self._count())
        self.l_crops.model().rowsMoved.connect(lambda *_: QTimer.singleShot(0, self._reordered))
        bottom = QWidget()
        v = QVBoxLayout(bottom)
        v.setContentsMargins(0, 2, 0, 0)
        h = QHBoxLayout()
        self.t_count = QLabel()
        h.addWidget(self.t_count)
        h.addStretch()
        h.addWidget(self._button("Sort by type", self.sort_crops, "Front, Booklet, …, Medium, Tray, Back"))
        v.addLayout(h)
        v.addWidget(self.l_crops)
        centre = QSplitter(Qt.Vertical)
        centre.addWidget(self.canvas)
        centre.addWidget(bottom)
        centre.setStretchFactor(0, 1)
        centre.setSizes([620, 190])

        self.tabs = QTabWidget()
        self.tabs.addTab(self._scrollable(self._build_crop_tab()), "Crop")
        self.tabs.addTab(self._scrollable(self._build_colour_tab()), "Colour")
        self.tabs.addTab(self._scrollable(self._build_release_tab()), "Release && folder")
        self.tabs.addTab(self._scrollable(self._build_settings_tab()), "Settings")

        everything = QSplitter()
        everything.addWidget(left)
        everything.addWidget(centre)
        everything.addWidget(self.tabs)
        everything.setStretchFactor(1, 1)
        everything.setSizes([250, 740, 410])
        self.setCentralWidget(everything)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.hide()
        self.statusBar().addPermanentWidget(self.progress_bar)
        for shortcut_key, f in (("R", lambda: self.quarters(1)), ("Shift+R", lambda: self.quarters(-1)),
                         ("+", lambda: self.fine_rotate(.1)), ("-", lambda: self.fine_rotate(-.1))):
            QShortcut(QKeySequence(shortcut_key), self, activated=f)      # text fields keep their keys
        for shortcut_key, t in TYPE_KEYS.items():
            QShortcut(QKeySequence(shortcut_key), self, activated=lambda t=t: self._toggle_type(t, not (self.active and t in self.active.types)))
        QShortcut(QKeySequence("Delete"), self.canvas, activated=self.remove_crop, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence("Delete"), self.l_crops, activated=self.remove_crop, context=Qt.WidgetShortcut)
        QShortcut(QKeySequence("PgDown"), self, activated=lambda: self._step_crop(1))
        QShortcut(QKeySequence("PgUp"), self, activated=lambda: self._step_crop(-1))
        self.resize(1380, 880)

    def _scrollable(self, w):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setFrameShape(QScrollArea.NoFrame)
        s.setWidget(w)
        s.setMinimumWidth(min(480, w.minimumSizeHint().width() + 24))     # room for the scroll bar
        return s

    def _build_crop_tab(self):
        w = self.w_crop = QWidget()
        v = QVBoxLayout(w)
        self.t_preview = QLabel()
        self.t_preview.setFixedHeight(150)
        self.t_preview.setAlignment(Qt.AlignCenter)
        self.t_preview.setStyleSheet("background:#3a3d41")
        v.addWidget(self.t_preview)
        self.t_size = QLabel()
        self.t_size.setAlignment(Qt.AlignCenter)
        v.addWidget(self.t_size)

        g = QGroupBox("MusicBrainz types")
        l = QGridLayout(g)
        l.setVerticalSpacing(3)
        self.k_types = {}
        for i, t in enumerate(core.MB_TYPES):
            shortcut_key = next((k for k, x in TYPE_KEYS.items() if x == t), "")
            c = QCheckBox(t + (f"  ({shortcut_key})" if shortcut_key else ""))
            c.clicked.connect(lambda included, t=t: self._toggle_type(t, included))
            self.k_types[t] = c
            l.addWidget(c, i // 3, i % 3)
        self.f_comment = QLineEdit()
        self.f_comment.setPlaceholderText("Comment, e.g. disc 1, side A, copy #32")
        self.f_comment.textEdited.connect(self._comment_changed)
        l.addWidget(self.f_comment, 6, 0, 1, 3)
        v.addWidget(g)

        g = QGroupBox("Rotation")
        l = QGridLayout(g)
        self.s_angle = QDoubleSpinBox()
        self.s_angle.setRange(-180, 180)
        self.s_angle.setDecimals(2)
        self.s_angle.setSingleStep(0.1)
        self.s_angle.setSuffix("°")
        self.s_angle.setWrapping(True)
        self.s_angle.setKeyboardTracking(False)
        self.s_angle.valueChanged.connect(self._angle_typed)
        l.addWidget(QLabel("Position in the scan"), 0, 0)
        l.addWidget(self.s_angle, 0, 1)
        l.addWidget(self._button("⟲ 90°", lambda: self.quarters(-1), "Rotate the finished image to the left (Shift+R)"), 0, 2)
        l.addWidget(self._button("⟳ 90°", lambda: self.quarters(1), "Rotate the finished image to the right (R)"), 0, 3)
        l.addWidget(self._button("Rotate all images like this", self.quarters_to_all,
                                "If all scans lay on the scanner the same way round"), 1, 0, 1, 4)
        v.addWidget(g)

        g = QGroupBox("Margin")
        l = QGridLayout(g)
        self.c_mode = QComboBox()
        for k, t in MODES:
            self.c_mode.addItem(t, k)
        self.c_mode.activated.connect(self._mode_changed)
        self.s_px = QDoubleSpinBox()
        self.s_px.setRange(-50, 100)
        self.s_px.setSingleStep(0.1)
        self.s_px.setDecimals(2)
        self.s_px.setSuffix(" mm")
        self.s_px.setKeyboardTracking(False)
        self.s_px.valueChanged.connect(self._px)
        self.t_px = QLabel()
        l.addWidget(self.c_mode, 0, 0, 1, 2)
        l.addWidget(self.t_px, 1, 0)
        l.addWidget(self.s_px, 1, 1)
        self.c_corners = QComboBox()
        self.c_corners.setToolTip("What fills the parts that reach beyond the scan after a rotation")
        for a, t in self.CORNERS:
            self.c_corners.addItem(t, a)
        self.c_corners.activated.connect(self._corners_changed)
        l.addWidget(QLabel("Missing corners"), 3, 0)
        l.addWidget(self.c_corners, 3, 1)
        l.addWidget(self._button("Detect again", self.redetect, "Detect this scan again; its crops are replaced"), 2, 0)
        l.addWidget(self._button("Whole scan", self.whole_scan, "Cut nothing off"), 2, 1)
        v.addWidget(g)

        g = QGroupBox("Aspect ratio")
        l = QGridLayout(g)
        self.c_ratio = QComboBox()
        self.c_ratio.addItem("Free (as detected)", None)
        group_name = ""
        for f in core.FORMATS:
            if f[0] != group_name:
                group_name = f[0]
                self.c_ratio.addItem(group_name)
                self.c_ratio.model().item(self.c_ratio.count() - 1).setEnabled(False)
            self.c_ratio.addItem("   " + format_text(f), f"{f[0]}: {f[1]}")
        self.c_ratio.setMaxVisibleItems(30)
        self.c_ratio.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.c_ratio.activated.connect(self._ratio_chosen)
        l.addWidget(self.c_ratio, 0, 0, 1, 2)
        self.b_suggest = self._button("", self.apply_suggestion, "Use this ratio and, if none is chosen yet, set the type")
        l.addWidget(self.b_suggest, 1, 0, 1, 2)
        self.k_extend = QCheckBox("Add background instead of cutting")
        self.k_extend.clicked.connect(self._extend_toggled)
        l.addWidget(self.k_extend, 2, 0, 1, 2)
        self.t_ratio = QLabel()
        self.t_ratio.setWordWrap(True)
        l.addWidget(self.t_ratio, 3, 0, 1, 2)
        self.b_exact = self._button("Set to exact size", self.exact_size,
                                  "Put a frame in the real size of the chosen format around the current centre, then move it")
        l.addWidget(self.b_exact, 4, 0)
        l.addWidget(self._button("For images of this size", self.ratio_to_similar,
                                "The same ratio for all crops of (almost) the same size"), 4, 1)
        v.addWidget(g)
        g = QGroupBox("More crops from this one")
        l = QGridLayout(g)
        l.addWidget(self._button("Left half", lambda: self.half_crop(-1), "Additional crop, e.g. the back of the booklet"), 0, 0)
        l.addWidget(self._button("Right half (front)", lambda: self.half_crop(1), "Additional crop: the front of the double page"), 0, 1)
        l.addWidget(self._button("Duplicate", self.duplicate), 1, 0)
        l.addWidget(self._button("Remove", self.remove_crop, "Del"), 1, 1)
        self.b_sheet = self._button("Merge", self.merge_crops)
        l.addWidget(self.b_sheet, 2, 0, 1, 2)
        v.addWidget(g)

        g = QGroupBox("Redact")
        l = QGridLayout(g)
        self.c_fill = QComboBox()
        for a, t in (("black", "Black"), ("white", "White"), ("surroundings", "Colour of the surroundings")):
            self.c_fill.addItem(t, a)
        l.addWidget(self._button("Draw area", lambda: self.tool("black"), "Ctrl+B"), 0, 0)
        l.addWidget(self.c_fill, 0, 1)
        self.b_last = self._button("Remove last area", lambda: self.remove_area(-1))
        l.addWidget(self.b_last, 1, 0, 1, 2)
        v.addWidget(g)

        v.addStretch()
        return w

    def _build_colour_tab(self):
        w = self.w_colour = QWidget()
        v = QVBoxLayout(w)
        self.t_colour = QLabel()
        self.t_colour.setWordWrap(True)
        v.addWidget(self.t_colour)
        g = QGroupBox("Scanner profile")
        l = QGridLayout(g)
        self.c_profile = QComboBox()
        self.c_profile.setToolTip("Used for this scan and for all scans you add from now on")
        self.c_profile.activated.connect(self._profile_chosen)
        l.addWidget(self.c_profile, 0, 0, 1, 2)
        l.addWidget(self._button("New profile …", lambda: self.new_profile("chart"),
                                 "From the scan of a colour chart, or by hand from the settings below"), 1, 0)
        self.b_profile_all = self._button("Use for all scans", self.profile_to_all, "Set this profile for every scan in the list")
        l.addWidget(self.b_profile_all, 1, 1)
        self.b_profile_del = self._button("Delete profile", self.delete_profile)
        l.addWidget(self.b_profile_del, 2, 0)
        self.t_profile = QLabel()
        self.t_profile.setWordWrap(True)
        l.addWidget(self.t_profile, 3, 0, 1, 2)
        v.addWidget(g)
        g = QGroupBox("White balance")
        l = QGridLayout(g)
        self.b_auto = self._button("Automatic", self.auto_neutral, "Looks for bright paper in the crop and makes it neutral")
        self.b_pipette = self._button("Pick white", lambda: self.tool("pipette"),
                                 "Then click a spot in the scan that should be white or grey")
        l.addWidget(self.b_auto, 0, 0)
        l.addWidget(self.b_pipette, 0, 1)
        self.t_neutral = QLabel()
        l.addWidget(self.t_neutral, 1, 0)
        self.b_neutral = self._button("Remove balance", lambda: self._set_colour(neutral=None))
        l.addWidget(self.b_neutral, 1, 1)
        v.addWidget(g)
        g = QGroupBox("Sliders (double-click a name: back to 0)")
        l = QGridLayout(g)
        self.r_colour = {}
        for i, (k, t, start_) in enumerate(COLOUR_SLIDERS):
            n = QLabel(t)
            n.mouseDoubleClickEvent = lambda _ev, k=k: self._set_colour(**{k: 0})
            x = QSlider(Qt.Horizontal)
            x.setRange(start_, 100)
            z = QLabel("0")
            z.setMinimumWidth(34)
            z.setAlignment(Qt.AlignRight)
            x.valueChanged.connect(lambda n, k=k: None if self.locked else self._set_colour(**{k: n}))
            l.addWidget(n, i, 0)
            l.addWidget(x, i, 1)
            l.addWidget(z, i, 2)
            self.r_colour[k] = (x, z)
        v.addWidget(g)
        h = QGridLayout()
        b = QPushButton("Show before (hold down)")
        b.pressed.connect(lambda: self._hide_colour(True))
        b.released.connect(lambda: self._hide_colour(False))
        h.addWidget(b, 0, 0, 1, 2)
        h.addWidget(self._button("Reset colour", self.reset_colour), 1, 0)
        h.addWidget(self._button("Use for all images", self.colour_to_all,
                                "Copy these settings to every image"), 1, 1)
        h.addWidget(self._button("Save as scanner profile …", lambda: self.new_profile("hand"),
                                 "Use these settings for every scan from this scanner"), 2, 0, 1, 2)
        v.addLayout(h)
        t = QLabel("With everything at 0 the colours stay exactly as in the scan. Many things look different on a screen than "
                   "in print, so when in doubt change little or nothing. Yellowed paper belongs to the original. "
                   "MusicBrainz does not want edited or “improved” images.")
        t.setWordWrap(True)
        v.addWidget(t)
        v.addStretch()
        return w

    def _build_release_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>Release on MusicBrainz</b>"))
        h = QHBoxLayout()
        self.f_url = QLineEdit()
        self.f_url.setPlaceholderText("Paste a link or MBID")
        self.f_url.returnPressed.connect(self.load_release)
        self.b_load = self._button("Load", self.load_release)
        h.addWidget(self.f_url)
        h.addWidget(self.b_load)
        v.addLayout(h)
        t = QLabel("Without a link you can fill in the fields yourself.")
        t.setWordWrap(True)
        v.addWidget(t)
        f = QFormLayout()
        self.f_rel = {}
        for k, t in (("artist", "Artist"), ("title", "Title"), ("date", "Date"), ("label", "Label"),
                     ("catno", "Catalogue number"), ("barcode", "Barcode"), ("format", "Format"), ("country", "Country")):
            x = QLineEdit()
            x.textChanged.connect(self._release_edited)
            self.f_rel[k] = x
            f.addRow(t, x)
        v.addLayout(f)
        v.addWidget(QLabel("<b>Folder for the finished images</b>"))
        self.f_folder = QLineEdit()
        self.f_folder.setPlaceholderText("Folder name")
        self.f_folder.textEdited.connect(self._folder_typed)
        h = QHBoxLayout()
        h.addWidget(self.f_folder)
        h.addWidget(self._button("↺", self._auto_folder, "Build the name from the pattern again"))
        v.addLayout(h)
        self.t_target = QLabel()
        self.t_target.setWordWrap(True)
        self.t_target.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.t_target)
        h = QHBoxLayout()
        h.addWidget(self._button("Choose location …", self.choose_target))
        h.addWidget(self._button("Next to the scans", self.target_beside, "Create the folder where the scans are"))
        v.addLayout(h)
        v.addWidget(QLabel("<b>Upload</b>"))
        self.b_upload = self._button("Open the cover art page on MusicBrainz", self.upload,
                                  "Opens the upload page of the release and the folder with the finished images")
        v.addWidget(self.b_upload)
        t = QLabel("Drop all images there at once. With the userscript “Cover Art Types from "
                   "Filenames” the types and comments are filled in already.")
        t.setWordWrap(True)
        v.addWidget(t)
        v.addStretch()
        return w

    def _build_settings_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.fe = {}

        def field_(k, x, signal, read_field, set_mode):
            self.fe[k] = (x, read_field, set_mode)
            signal.connect(lambda *_: self._setting_changed(k))
            return x

        def combo(k, vals):
            c = QComboBox()
            for a, b in vals:
                c.addItem(b, a)
            return field_(k, c, c.currentIndexChanged, c.currentData, lambda x: c.setCurrentIndex(max(0, c.findData(x))))

        def num(k, a, b):
            s = QDoubleSpinBox()
            s.setRange(a, b)
            s.setSingleStep(0.1)
            s.setSuffix(" mm")
            return field_(k, s, s.valueChanged, s.value, s.setValue)

        def checkbox(k, t):
            c = QCheckBox(t)
            return field_(k, c, c.toggled, c.isChecked, c.setChecked)

        def text(k):
            x = QLineEdit()
            return field_(k, x, x.textChanged, x.text, x.setText)
        g = QGroupBox("Margins")
        f = QFormLayout(g)
        f.addRow("Default", combo("crop_mode", MODES[:3]))
        f.addRow("Full bleed: extra trim", num("trim_mm", 0, 20))
        f.addRow("Background: margin", num("margin_mm", 0, 50))
        f.addRow("Missing corners", combo("corners", self.CORNERS))
        f.addRow(checkbox("auto_ratio", "Fit recognised formats exactly to their ratio"))
        f.addRow(checkbox("media_bg", "Always show background for type Medium"))
        v.addWidget(g)
        g = QGroupBox("Detection")
        f = QFormLayout(g)
        f.addRow("Scanner lid", combo("lid", [("auto", "Automatic"), ("brightness", "Bright"), ("dark", "Dark")]))
        s = QSlider(Qt.Horizontal)
        s.setRange(30, 300)
        f.addRow("Sensitivity", field_("sensitivity", s, s.valueChanged, s.value, s.setValue))
        f.addRow(checkbox("several", "Separate several items on one scan"))
        f.addRow(self._button("Detect all scans again", self.redetect_all))
        v.addWidget(g)
        g = QGroupBox("Saving")
        f = QFormLayout(g)
        f.addRow("File format", combo("format", [("original", "Same as the scan"), ("png", "PNG (lossless)"), ("jpeg", "JPEG"),
                                                 ("tiff", "TIFF (lossless)"), ("webp", "WebP (lossless)")]))
        f.addRow("JPEG quality", combo("jpeg", [("original", "Same as the scan"), ("maximum", "Maximum (larger files)")]))
        t = QLabel("MusicBrainz accepts JPG, PNG, GIF and PDF, but not TIFF or WebP.")
        t.setWordWrap(True)
        f.addRow(t)
        f.addRow(checkbox("originals", "Also copy the originals to “Originals”"))
        f.addRow(checkbox("overview", "Show an overview of all images first"))
        f.addRow(checkbox("open_after", "Open the folder afterwards"))
        v.addWidget(g)
        g = QGroupBox("Names")
        f = QFormLayout(g)
        f.addRow("File", text("file_name"))
        f.addRow("Folder", text("folder"))
        t = QLabel("File: {no} {types} {comment} {original}<br>Both: {artist} {title} {year} {date} {catno} {label} "
                   "{barcode} {format} {country} {mbid}<br>Empty ones disappear with their brackets.")
        t.setWordWrap(True)
        t.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow(t)
        v.addWidget(g)
        v.addWidget(self._button("Reset settings", self.reset_settings))
        v.addStretch()
        return w

    # --- Settings
    def _show_settings(self):
        self.locked = True
        for k, (_, _, set_mode) in self.fe.items():
            set_mode(self.e[k])
        self.locked = False

    def _setting_changed(self, k):
        if self.locked:
            return
        self._check_state()
        self.e[k] = self.fe[k][1]()
        self._remember()
        if k in ("crop_mode", "trim_mm", "margin_mm", "media_bg", "auto_ratio"):
            for t in self.crops:
                t.compute(self.e)
        self._refresh_all()
        self.state = self._state()      # settings apply to everything and are not part of the undo steps

    def _remember(self):
        try:
            with open(settings_path(), "w", encoding="utf-8") as f:
                json.dump(self.e, f, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def reset_settings(self):
        self._check_state()
        self.e.update({k: v for k, v in DEFAULTS.items() if k not in ("last_folder", "profile")})
        self._remember()
        self._show_settings()
        for t in self.crops:
            t.compute(self.e)
        self._refresh_all()
        self.state = self._state()

    # --- Files
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        da = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if da:
            self.add_files(da)
        else:
            self.statusBar().showMessage("This is an image from a web page. Please save it first and then drag the file here.", 10000)

    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with scans", self.e["last_folder"])
        if d:
            self.add_files([d])

    def open_images(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Scans", self.e["last_folder"],
                                             "Scans (" + " ".join("*" + x for x in core.EXTENSIONS) + ")")
        self.add_files(fs)

    def add_files(self, paths):
        every = []
        for p in paths:
            if os.path.isdir(p):
                every += [os.path.join(p, n) for n in os.listdir(p)]
            else:
                every.append(p)
        num = lambda s: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]
        da = {os.path.normcase(b.file_path) for b in self.scans}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        new = [os.path.normpath(p) for p in sorted(every, key=lambda p: num(os.path.basename(p)))
               if os.path.isfile(p) and p.lower().endswith(core.EXTENSIONS) and os.path.normcase(os.path.normpath(p)) not in da]
        new = [(p, i, n) for p in new for n in [core.page_count(p)] for i in range(n)]
        QApplication.restoreOverrideCursor()
        if not new:
            if paths:
                self.statusBar().showMessage("No new images found.", 6000)
            return
        self._check_state()
        self.e["last_folder"] = os.path.dirname(new[0][0])
        self._remember()
        for p, page, start_ in new:
            b = ScanItem(p, page, start_)
            b.profile = self.e["profile"] if self.e["profile"] in PROFILES else ""
            self.scans.append(b)
            i = QListWidgetItem(b.name)
            i.setToolTip(p)
            self.l_scans.addItem(i)
            self._read(b)
        if self.active_scan is None:
            self.l_scans.setCurrentRow(0)
        self._refresh_all()
        self.state = self._state()

    def _read(self, b):
        b.done, b.error_text, b.hint = False, "", ""
        a = Job(load_and_detect, b.file_path, b.page, dict(self.e), b.sheet, b.restored is None)
        a.s.done.connect(lambda r, a=a: (Job.pending.discard(a), self._scan_loaded(b, r)))
        a.s.error_text.connect(lambda t, a=a: (Job.pending.discard(a), self._read_failed(b, t)))
        self.pool.start(a)

    def _read_failed(self, b, t):
        if b not in self.scans:
            return
        b.error_text, b.restored, b.again = f"Not readable: {t}", None, False
        self.l_scans.item(self.scans.index(b)).setText(f"⚠ {b.name}\n{b.error_text}")
        self.canvas.update()
        self._refresh_all()

    def _scan_loaded(self, b, r):
        if b not in self.scans:
            return
        self._check_state()
        again, restored = b.again, b.restored
        b.dims, b.small, detections, b.art, dpi, b.crop_mode, b.icc = r
        b.pxmm, b.has_dpi = (dpi or 300) / 25.4, bool(dpi)
        b.again, b._covered = False, None
        b.qsmall = qimage(b.small.arr)
        b.done = True
        W, H = b.dims
        hints = []
        if restored is not None:
            crops = [Crop.from_state(b, d) for d in restored]
            for t, d in zip(crops, restored):
                t.slot = d["slot"]
            detections = [t.detection for t in crops]
            hints = [b.hint] if b.hint else []
            b.restored = None
        elif not detections:
            hints.append("No edge detected – the whole scan is selected")
            f = core.detection_from_frame(Frame(W / 2, H / 2, W, H))
            crops = [Crop(b, f, core.guess_types(b.file_path), f.frame("edge"))]
        else:
            if min(f.confidence for f in detections) < 0.6:
                hints.append("Uncertain edge – please check crop and rotation")
            detections.sort(key=lambda f: (round(f.cy / (H / 4)), f.cx))
            if any(f.spine for f in detections):
                hints.append("Only the spine is selected – please check")
            if any(f.sheet for f in detections):
                hints.append("Several flush images treated as one sheet")
            crops = [Crop(b, f, ["Spine"] if f.spine else core.guess_types(b.file_path, f.round_shape)) for f in detections]
        b.hint = " · ".join(hints)
        bg = next((f.bg for f in detections if f.bg), None)
        b.bg8 = self._bg8(bg, b)
        for t in crops:
            if restored is None:
                t.compute(self.e)
        # insert in the order of the scans, even if they are not finished in that order
        rank = self.scans.index(b)
        pos = len(self.crops)
        for i, t in enumerate(self.crops):
            if self.scans.index(t.scan_item) > rank:
                pos = i
                break
        self.crops[pos:pos] = crops
        if restored is not None:
            self.crops.sort(key=lambda t: getattr(t, "slot", 1e9))
        it = self.l_scans.item(rank)
        it.setIcon(self._icon(b))
        it.setText(("⚠ " if hints else "") + b.name)
        it.setToolTip(b.file_path + ("\n" + b.hint if hints else ""))
        if hints:
            it.setBackground(QColor(240, 176, 0, 70))
        else:
            it.setBackground(QBrush())
        self.saved = False
        if b is self.active_scan:
            self.active = crops[0] if crops else None
            self.canvas.scan_item = None
            self._load_full(b)
        self._refresh_all()
        if not again:                 # freshly loaded is not a step to undo
            self.state = self._state()
            self._save_session()

    def _bg8(self, bg, b):
        if bg is None:
            return (255.0, 255.0, 255.0)
        # colour from the small view: the most frequent pixels at the border
        a = b.small.arr
        r = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
        q = (r // 12).astype(int) @ np.array([1024, 32, 1])
        w, n = np.unique(q, return_counts=True)
        return tuple(float(x) for x in np.median(r[q == w[n.argmax()]], axis=0))

    def _icon(self, b):
        return QIcon(QPixmap.fromImage(b.qsmall.scaled(240, 192, Qt.KeepAspectRatio, Qt.SmoothTransformation)))

    def _load_full(self, b):
        if max(b.dims) <= PREVIEW_SIZE:
            return
        a = Job(lambda: qimage(core.load_scan(b.file_path, b.page).rgb8()))

        def da(q, a=a):
            Job.pending.discard(a)
            if self.canvas.scan_item is b:
                self.canvas.full = q
                self.canvas.update()
        a.s.done.connect(da)
        a.s.error_text.connect(lambda t, a=a: Job.pending.discard(a))
        self.pool.start(a, 1)

    def remove_scan(self):
        b = self.active_scan
        if not b:
            return
        i = self.scans.index(b)
        self.scans.remove(b)
        self.crops = [t for t in self.crops if t.scan_item is not b]
        self.active = self.active_scan = None
        self.saved = False
        self.l_scans.takeItem(i)
        self._scan_selected(self.l_scans.currentRow())

    def redetect(self):
        if self.active_scan and self.active_scan.done:
            self._reread(self.active_scan)

    def redetect_all(self):
        if any(t.crop_mode == "manual" for t in self.crops) and not self._ask(
                "All crops are replaced, also those set by hand and their types. Continue?"):
            return
        for b in self.scans:
            if b.done:
                self._reread(b)

    def _reread(self, b):
        self._check_state()
        b.again = True
        self.crops = [t for t in self.crops if t.scan_item is not b]
        if self.active and self.active.scan_item is b:
            self.active = None
        self._read(b)
        self._refresh_all()

    def _ask(self, t):
        return QMessageBox.question(self, "MBscancrop", t) == QMessageBox.Yes

    # --- Selection
    def _scan_selected(self, i):
        b = self.scans[i] if 0 <= i < len(self.scans) else None
        if b is self.active_scan and b is not None:
            return
        self.active_scan = b
        if not self.active or self.active.scan_item is not b:
            self.active = next((t for t in self.crops if t.scan_item is b), None)
        self._refresh_all()
        if b and b.done:
            self._load_full(b)

    def select_crop(self, t):
        self.active = t
        if t.scan_item is not self.active_scan:
            self.l_scans.setCurrentRow(self.scans.index(t.scan_item))
        self._refresh_all()

    def _crop_selected(self, it, _previous_=None):
        if not self.locked and it is not None:
            t = it.data(Qt.UserRole)
            if t in self.crops and t is not self.active:
                self.select_crop(t)

    def _step_crop(self, d):
        if self.active in self.crops:
            self.select_crop(self.crops[max(0, min(len(self.crops) - 1, self.crops.index(self.active) + d))])

    def _reordered(self):
        n = [self.l_crops.item(i).data(Qt.UserRole) for i in range(self.l_crops.count())]
        if len(n) == len(self.crops):
            self.crops = n
        self._refresh_all()

    def sort_crops(self):
        rank = lambda t: min((core.TYPE_RANK.index(x) for x in t.types), default=99)
        self.crops.sort(key=rank)
        self._refresh_all()

    # --- Display
    def vals(self):
        r = {k: f.text().strip() for k, f in self.f_rel.items()}
        r["year"] = r["date"][:4]
        r["mbid"] = self.release.get("mbid", "")
        return r

    def names(self):
        """File name for each ticked crop. The number only counts what is saved."""
        included = [t for t in self.crops if t.included]
        st = max(2, len(str(len(included))))
        w, out, da = self.vals(), {}, set()
        for i, t in enumerate(included, 1):
            type_name = ", ".join(x for x in core.MB_TYPES if x in t.types)
            n = core.clean_name(core.fill_pattern(self.e["file_name"], dict(w, no=str(i).zfill(st), types=type_name, comment=t.comment.strip(),
                                                               original=t.scan_item.stem)))
            n = n or str(i).zfill(st)
            base_, k = n, 2
            while n.lower() in da:
                n = f"{base_} [{k}]"
                k += 1
            da.add(n.lower())
            out[t] = n
        return out

    def _refresh_all(self):
        if self.locked:
            return
        self.locked = True
        self.l_crops.clear()
        na = self.names()
        for t in self.crops:
            it = QListWidgetItem()
            it.setData(Qt.UserRole, t)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsDropEnabled)
            it.setCheckState(Qt.Checked if t.included else Qt.Unchecked)
            it.setText((na.get(t, "—") + core.extension(t.scan_item.file_path, t.scan_item.art, self.e["format"]) if t in na else "(is not saved)")
                       + f"      ← {t.scan_item.name}")
            if not t.types:
                it.setForeground(QColor("#b07800"))
                it.setToolTip("No MusicBrainz type chosen yet")
            self.l_crops.addItem(it)
            if t is self.active:
                self.l_crops.setCurrentItem(it)
        self.locked = False
        self._show_count(len(na))
        self._show_crop()
        self.canvas.show_crop(self.active_scan, [t for t in self.crops if t.scan_item is self.active_scan], self.active)
        self._show_target()
        self.state_timer.start()

    def _show_count(self, n):
        pending = sum(not (b.done or b.error_text) for b in self.scans)
        without = sum(not t.types for t in self.crops if t.included)
        foreign = {x for x in (core.extension(t.scan_item.file_path, t.scan_item.art, self.e["format"]).lower() for t in self.crops
                             if t.included) if x not in core.MB_EXTENSIONS}
        self.t_count.setText(f"<b>Finished images: {n}</b>" + (f" · {', '.join(sorted(foreign))} is not accepted by MusicBrainz" if foreign else "") + (f" · {without} still without a type" if without else "")
                              + (f" · {pending} scans being read …" if pending else ""))
        self.a_overview.setEnabled(n > 0)
        self.a_save.setEnabled(n > 0 and not pending and not self.progress_bar.isVisible())

    def _count(self):
        if self.locked:
            return
        for i in range(self.l_crops.count()):
            it = self.l_crops.item(i)
            it.data(Qt.UserRole).included = it.checkState() == Qt.Checked
        self.saved = False
        QTimer.singleShot(0, self._refresh_all)

    def _show_crop(self):
        t = self.active
        self.w_crop.setEnabled(t is not None)
        self._show_colour()
        if t is None:
            self.t_preview.clear()
            self.t_size.setText("No crop selected")
            return
        s, self.locked = self.locked, True
        self.s_angle.setValue(t.frame.angle)
        m = t.effective_mode(self.e)
        self.c_mode.setCurrentIndex(self.c_mode.findData(m))
        self.t_px.setText({"full_bleed": "Extra trim", "background": "Margin around the object"}.get(m, "Margin"))
        self.s_px.setEnabled(m in ("full_bleed", "background"))
        self.s_px.setValue({"full_bleed": self.e["trim_mm"] if t.trim is None else t.trim,
                            "background": self.e["margin_mm"] if t.margin is None else t.margin}.get(m, 0))
        for x, c in self.k_types.items():
            c.setChecked(x in t.types)
        if self.f_comment.text() != t.comment:
            self.f_comment.setText(t.comment)
        self._show_ratio(t)
        self.locked = s
        self.b_last.setEnabled(bool(t.scan_item.areas))
        n = sum(x.scan_item is t.scan_item for x in self.crops)
        self.b_sheet.setText("All crops of this scan into one" if n > 1 else
                             ("Images separately instead of one sheet" if t.scan_item.sheet else "Images as one sheet"))
        w, h = round(t.frame.w), round(t.frame.h)
        if t.quarters % 2:
            w, h = h, w
        self.c_corners.setCurrentIndex(self.c_corners.findData(t.corners or self.e["corners"]))
        missing = core.missing_share(t.frame, *t.scan_item.dims, t.scan_border())
        k = t.scan_item.pxmm
        mm = f" · {fmt_number(w / k)} × {fmt_number(h / k)} mm" if t.scan_item.has_dpi else ""
        self.t_size.setText(f"{w} × {h} px{mm}" + (f" · {fmt_number(max(0.1, missing * 100))} % outside the scan, will be filled" if missing > 0.0005 else ""))
        q = result_image(t, self.e)
        if not q.isNull():
            d = self.devicePixelRatioF()
            p = QPixmap.fromImage(q.scaled(int(320 * d), int(144 * d), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            p.setDevicePixelRatio(d)
            self.t_preview.setPixmap(p)

    def _changed(self):
        self.saved = False
        self._show_crop()
        self.canvas.update()
        self.state_timer.start()

    def concerns(self, t):
        """Reasons to look at an image again before saving."""
        g = []
        if t.crop_mode != "manual" and t.detection.confidence < 0.6:
            g.append("Uncertain edge")
        if t.loss > 0.03:
            g.append(f"Ratio cuts off {t.loss * 100:.0f} %")
        if not t.types:
            g.append("No type yet")
        return g

    def overview(self, save_clicked):
        d = Overview(self, save_clicked)
        yes = d.exec() == QDialog.Accepted
        if d.target in self.crops:
            self.select_crop(d.target)
        return yes

    # --- Undo and session
    def _state(self):
        return (list(self.scans), {b: (list(b.areas), b.sheet, b.profile) for b in self.scans if b.done},
                [(t.scan_item, t.state()) for t in self.crops])

    def _check_state(self):
        """Store the previous state after a change. Quick sequences (dragging, sliders) become one step."""
        self.state_timer.stop()
        if self.canvas.drag or any(b.again for b in self.scans):
            return self.state_timer.start()
        n = self._state()
        if n != self.state:
            self.undo_stack = self.undo_stack[-99:] + [self.state]
            self.redo_stack.clear()
            self.state = n
        self.a_undo.setEnabled(bool(self.undo_stack))
        self.a_redo.setEnabled(bool(self.redo_stack))
        self._save_session()

    def history_step(self, direction):
        self._check_state()
        if self.canvas.drag or any(b.again for b in self.scans):
            return
        start_, after = (self.undo_stack, self.redo_stack) if direction < 0 else (self.redo_stack, self.undo_stack)
        if not start_:
            return
        after.append(self.state)
        scans, scan_states, crops = start_.pop()
        slot = self.crops.index(self.active) if self.active in self.crops else 0
        # scans added since then do not belong to this step and stay
        new = [b for b in self.scans if b not in scans]
        rest = [t for t in self.crops if t.scan_item in new or t.scan_item not in scan_states and t.scan_item in self.scans]
        active_scan = self.active_scan
        if self.scans != scans + new:
            self.scans = scans + new
            self.l_scans.blockSignals(True)
            self.l_scans.clear()
            for b in self.scans:
                self.l_scans.addItem(self._list_row(b))
                if not (b.done or b.error_text):
                    self._read(b)
            self.l_scans.blockSignals(False)
        for b, (fl, sheet, profile) in scan_states.items():
            b.areas, b.sheet, b.profile, b._covered = list(fl), sheet, profile, None
        self.crops = [Crop.from_state(b, d) for b, d in crops] + rest
        for t in self.crops:
            t.compute(self.e)
        self.active = self.crops[min(slot, len(self.crops) - 1)] if self.crops else None
        # jump to where something has changed
        now = self._state()
        different = [i for i, x in enumerate(now[2]) if x not in self.state[2]
                     or now[1].get(x[0], ())[2:] != self.state[1].get(x[0], ())[2:]]
        if different:
            self.active = self.crops[different[0]]
        self.active_scan = self.active.scan_item if self.active else (active_scan if active_scan in self.scans else None)
        self.l_scans.blockSignals(True)
        self.l_scans.setCurrentRow(self.scans.index(self.active_scan) if self.active_scan else -1)
        self.l_scans.blockSignals(False)
        if self.active_scan and self.active_scan.done and self.active_scan is not active_scan:
            self._load_full(self.active_scan)
        self.saved = False
        self._refresh_all()
        self.state = self._state()
        self.statusBar().showMessage("Undone" if direction < 0 else "Redone", 3000)
        self._check_state()

    def _list_row(self, b):
        i = QListWidgetItem(("⚠ " if b.hint or b.error_text else "") + b.name)
        i.setToolTip(b.file_path + ("\n" + b.hint if b.hint else ""))
        if b.done:
            i.setIcon(self._icon(b))
            if b.hint:
                i.setBackground(QColor(240, 176, 0, 70))
        return i

    def _save_session(self):
        """Keep remembering the state of the work, so that a crash or closing loses nothing."""
        if any(b.restored is not None for b in self.scans):
            return
        try:
            if not self.crops or self.saved:
                if os.path.exists(session_path()) and (self.scans or self.undo_stack):
                    os.remove(session_path())
                return
            done = [b for b in self.scans if b.done]
            d = dict(version=1, timestamp=time.time(), release=self.release, fields={k: f.text() for k, f in self.f_rel.items()},
                     folder=self.f_folder.text() if self.folder_by_hand else None,
                     scans=[dict(file_path=b.file_path, page=b.page, name=b.name, stem=b.stem, sheet=b.sheet, hint=b.hint, profile=b.profile,
                                  file_name=self._fingerprint(b.file_path), areas=[[vars(f), a] for f, a in b.areas])
                             for b in done],
                     crops=[dict(t.state(), scan_item=done.index(t.scan_item)) for t in self.crops])
            with open(session_path() + ".new", "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else list(x))
            os.replace(session_path() + ".new", session_path())
        except OSError:
            pass

    @staticmethod
    def _fingerprint(file_path):
        try:
            z = os.stat(file_path)
            return [z.st_size, int(z.st_mtime)]
        except OSError:
            return None

    def offer_session(self):
        try:
            with open(session_path(), encoding="utf-8") as f:
                d = json.load(f)
            n, when = len(d["crops"]), time.strftime("%d %b at %H:%M", time.localtime(d["timestamp"]))
        except (OSError, ValueError, KeyError, TypeError):
            return
        if n and self._ask(f"From {when} there are {n} crops that are not saved yet. Continue there?"):
            try:
                self.load_session(d)
            except (KeyError, TypeError, ValueError, IndexError):
                self.scans, self.crops = [], []
                self.l_scans.clear()
                self._refresh_all()
                QMessageBox.warning(self, "MBscancrop", "The remembered session is not readable.")

    def load_session(self, d):
        missing, different = [], []
        self.release = d["release"]
        for k, f in self.f_rel.items():
            f.setText(d["fields"].get(k, ""))
        if d["folder"] is not None:
            self.folder_by_hand = True
            self.f_folder.setText(d["folder"])
        for i, x in enumerate(d["scans"]):
            fingerprint = self._fingerprint(x["file_path"])
            if fingerprint is None:
                missing.append(x["name"])
                continue
            b = ScanItem(x["file_path"], x["page"])
            b.name, b.stem, b.sheet, b.hint = x["name"], x["stem"], x["sheet"], x["hint"]
            b.profile = x.get("profile", "")
            if fingerprint == x["file_name"]:
                b.areas = [(Frame(**f), a) for f, a in x["areas"]]
                b.restored = [dict(t, slot=j) for j, t in enumerate(d["crops"]) if t["scan_item"] == i]
            else:
                different.append(x["name"])
            self.scans.append(b)
            self.l_scans.addItem(QListWidgetItem(b.name))
        for b in self.scans:
            h = b.hint
            self._read(b)
            b.hint = h
        if self.scans:
            self.l_scans.setCurrentRow(0)
        self._refresh_all()
        self.state = self._state()
        t = [f"No longer there: {', '.join(missing)}"] if missing else []
        if different:
            t.append(f"Changed since then and therefore detected again (please redo the redactions): {', '.join(different)}")
        if t:
            QMessageBox.warning(self, "MBscancrop", "\n\n".join(t))

    # --- Aspect ratio
    def _show_ratio(self, t):
        v, fs = t.effective_ratio(self.e), t.recognised()
        i = self.c_ratio.findData(t.ratio_name) if t.ratio and t.ratio_name else 0
        self.c_ratio.setCurrentIndex(max(0, i))
        self.b_suggest.setVisible(bool(fs))
        if fs:
            self.b_suggest.setText(f"Recognised: {fs[0][0]}, {format_text(fs[0])}")
        go_on = t.effective_mode(self.e) == "background" if t.ratio_extend is None else t.ratio_extend
        self.k_extend.setChecked(go_on)
        self.k_extend.setEnabled(bool(v))
        self.b_exact.setEnabled(t.scan_item.has_dpi and bool(t.ratio) and not t.ratio_name.startswith("General"))
        s = ""
        if t.loss > 0.03:
            s = (f"<span style='color:#b07800'>⚠ Cuts off {t.loss * 100:.0f} % of the image. "
                 "The original probably has a different ratio. MusicBrainz does not want square versions "
                 "of images that are not square.</span>")
        elif v and t.loss > 0.0005:
            s = f"Cuts off {fmt_number(max(0.1, t.loss * 100))} %."
        elif not t.scan_item.has_dpi:
            s = "The scan has no resolution, so its size cannot be compared with standard sizes."
        self.t_ratio.setText(s)
        self.t_ratio.setVisible(bool(s))

    def _set_ratio(self, t, v, name=""):
        t.ratio, t.ratio_name = v, name
        if t.crop_mode == "manual":
            t.fit_to_ratio(v, self.e)
        else:
            t.compute(self.e)

    def _ratio_chosen(self, _i):
        if self.active:
            n = self.c_ratio.currentData()
            f = next((f for f in core.FORMATS if f"{f[0]}: {f[1]}" == n), None)
            self._set_ratio(self.active, (f[2] / f[3] if f[3] else 1.0) if f else 0, n if f else "")
            self._changed()

    def apply_suggestion(self):
        fs = self.active.recognised() if self.active else []
        if fs:
            f = fs[0]
            self._set_ratio(self.active, f[2] / f[3] if f[3] else 1.0, f"{f[0]}: {f[1]}")
            if not self.active.types and f[4]:
                self.active.types = [x for x in core.MB_TYPES if x in f[4]]
                self.active.compute(self.e)
            self.saved = False
            self._refresh_all()

    def _extend_toggled(self, included):
        if self.active:
            self.active.ratio_extend = included
            self._set_ratio(self.active, self.active.ratio, self.active.ratio_name)
            self._changed()

    def exact_size(self):
        t = self.active
        f = next((f for f in core.FORMATS if t and f"{f[0]}: {f[1]}" == t.ratio_name), None)
        if f and t.scan_item.has_dpi:
            k, r = t.scan_item.pxmm, t.frame
            b, h = f[2], f[3] or f[2]
            if (b > h) != (r.w > r.h) and b != h:
                b, h = h, b
            t.frame = Frame(r.cx, r.cy, b * k, h * k, r.angle)
            t.loss = 0.0
            t.by_hand()
            self._changed()

    def ratio_to_similar(self):
        t = self.active
        if not t:
            return
        def measure(x):
            r = x.detection.frame("edge") if x.crop_mode != "manual" else x.frame
            return sorted((r.w / x.scan_item.pxmm, r.h / x.scan_item.pxmm))
        n, m = 0, measure(t)
        for x in self.crops:
            if x is not t and x.detection.round_shape == t.detection.round_shape and all(abs(a - b) <= 0.02 * b for a, b in zip(measure(x), m)):
                x.ratio_extend = t.ratio_extend
                self._set_ratio(x, t.ratio, t.ratio_name)
                n += 1
        self._changed()
        self._refresh_all()
        self.statusBar().showMessage(f"Used for {n} more images", 6000)

    # --- Colour
    def _show_colour(self):
        t = self.active
        m = t.scan_item.crop_mode if t else ""
        for g in self.w_colour.findChildren(QGroupBox):          # profiles can be made without a scan
            g.setEnabled(m != "CMYK" and (t is not None or g.title() == "Scanner profile"))
        s, self.locked = self.locked, True
        f = dict(core.COLOUR_NEUTRAL, **(t.colour or {})) if t else dict(core.COLOUR_NEUTRAL)
        grey = m in ("L", "LA")
        for k, (x, z) in self.r_colour.items():
            x.setValue(f[k])
            z.setText(f"{f[k]:+d}" if f[k] else "0")
            x.setEnabled(not grey or k not in ("warmth", "tint", "saturation"))
        for b in (self.b_auto, self.b_pipette):
            b.setEnabled(not grey)
        self.b_neutral.setEnabled(bool(f["neutral"]))
        if f["neutral"]:
            c = [round(q * 255) for q in f["neutral"]]
            self.t_neutral.setText(f"<span style='background:rgb({c[0]},{c[1]},{c[2]})'>&nbsp;&nbsp;&nbsp;&nbsp;</span> counts as neutral")
        else:
            self.t_neutral.setText("No balance")
        self.t_colour.setText("CMYK scans stay unchanged, because a correction here would falsify the printing colours." if m == "CMYK"
                             else "Greyscale scan: hue and saturation do not exist here." if grey
                             else "For the selected image: " + ("<b>colours changed</b>" if t and t.effective_colour() else "colours as in the scan"))
        self._show_profiles(t)
        self.locked = s

    def _show_profiles(self, t):
        name = t.scan_item.profile if t else self.e["profile"]
        self.c_profile.clear()
        self.c_profile.addItem("None", "")
        for n in sorted(PROFILES, key=str.lower):
            self.c_profile.addItem(n, n)
        self.c_profile.setCurrentIndex(max(0, self.c_profile.findData(name)))
        p = PROFILES.get(name)
        self.b_profile_del.setEnabled(p is not None)
        self.b_profile_all.setEnabled(len(self.scans) > 1)
        s = ""
        if p:
            c = next((x for x in p["steps"] if "matrix" in x), None)
            s = "Set by hand." if c is None else (f"From a colour chart: average difference {c['before']:.1f} before, "
                                                 f"{c['after']:.1f} after (1 is barely visible).")
            if c and t and t.scan_item.crop_mode in ("L", "LA"):
                s = "A profile from a colour chart has no effect on greyscale scans."
            elif c and t and t.scan_item.icc != c.get("icc", ""):
                s += (" <span style='color:#b07800'>⚠ This scan has another colour setting than the chart "
                      f"(“{t.scan_item.icc or 'none'}” instead of “{c.get('icc') or 'none'}”). Was it made with the same scanner "
                      "and the same settings?</span>")
        self.t_profile.setText(s)
        self.t_profile.setVisible(bool(s))

    def _profile_chosen(self, _i):
        name = self.c_profile.currentData()
        self.e["profile"] = name
        self._remember()
        if self.active_scan:
            self.active_scan.profile = name
            self._changed()

    def profile_to_all(self):
        name = self.c_profile.currentData()
        for b in self.scans:
            b.profile = name
        self.e["profile"] = name
        self._remember()
        self._changed()
        self.statusBar().showMessage(f"{'Profile “' + name + '”' if name else 'No profile'} for {len(self.scans)} scans "
                                     "(Ctrl+Z undoes it)", 6000)

    def new_profile(self, way):
        d = ProfileDialog(self, way)
        if d.exec() != QDialog.Accepted:
            return
        name, steps, by_hand = d.result_
        PROFILES[name] = dict(steps=steps, created=time.strftime("%Y-%m-%d"))
        save_profiles()
        if by_hand and self.active:            # the settings are part of the profile now
            self.active.colour = None
        for b in self.scans:
            b._profiled = (None, None)
            b.profile = name
        self.e["profile"] = name
        self._remember()
        self._changed()
        self.statusBar().showMessage(f"Profile “{name}” is used for all scans in the list and for new ones", 8000)

    def delete_profile(self):
        name = self.c_profile.currentData()
        if name in PROFILES and self._ask(f"Delete the profile “{name}”? This cannot be undone. Scans that use it get their "
                                          "original colours back; finished images stay as they are."):
            del PROFILES[name]
            save_profiles()
            if self.e["profile"] == name:
                self.e["profile"] = ""
                self._remember()
            self._changed()

    def _set_colour(self, **k):
        if self.active:
            f = dict(core.COLOUR_NEUTRAL, **(self.active.colour or {})) | k
            self.active.colour = f if core.colour_active(f) else None
            self._changed()

    def neutral_point(self, p):
        """The average colour around the clicked point is to become neutral."""
        b = self.active_scan
        if not self.active or not b:
            return
        a = b.profiled()
        k = a.shape[1] / b.dims[0]
        x, y = int(p[0] * k), int(p[1] * k)
        f = np.median(a[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3), axis=0) / 255
        if f.max() < 0.25:
            self.statusBar().showMessage("This spot is too dark. Please click something white or light grey.", 8000)
            return
        if f.max() - f.min() > 0.3:
            self.statusBar().showMessage("This spot is strongly coloured, the balance shifts all colours clearly. "
                                         "Ctrl+Z undoes it.", 10000)
        self._set_colour(neutral=[round(float(q), 4) for q in f])

    def auto_neutral(self):
        t = self.active
        if not t:
            return
        q = result_image(t, self.e, only_profile=True)
        if q.isNull():
            return
        z = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
        f = core.find_paper_white(z.reshape(q.height(), q.width(), 3))
        if f is None:
            self.statusBar().showMessage("No bright paper found in this image. Please use “Pick white”.", 8000)
        elif max(f) - min(f) < 0.013:
            self.statusBar().showMessage("The paper is neutral already, there is nothing to balance.", 8000)
        else:
            self._set_colour(neutral=[round(x, 4) for x in f])

    def reset_colour(self):
        if self.active:
            self.active.colour = None
            self._changed()

    def colour_to_all(self):
        if self.active:
            for t in self.crops:
                t.colour = dict(self.active.colour) if self.active.colour else None
            self._changed()
            self.statusBar().showMessage(f"Colour used for {len(self.crops)} images (Ctrl+Z undoes it)", 6000)

    def _hide_colour(self, included):
        self.canvas.colour_hidden = included
        self.canvas.update()

    # --- Editing
    def tool(self, w):
        if w and (not self.active_scan or not self.active_scan.done or (w == "guide" and not self.active) or self.canvas.tool == w):
            w = None
        self.canvas.tool = w
        self.a_new.setChecked(w == "new")
        self.a_line.setChecked(w == "guide")
        self.a_redact.setChecked(w == "black")
        if w and self.canvas.result:
            self.a_result.setChecked(False)
            self.canvas.result = False
        self.canvas.setFocus()
        self.canvas.update()

    def toggle_result(self):
        self.canvas.result = self.a_result.isChecked()
        self.canvas.update()

    def redact_area(self, r):
        self.active_scan.areas.append((r, self.c_fill.currentData()))
        self._areas_changed()

    def remove_area(self, i):
        if self.active_scan and self.active_scan.areas:
            self.active_scan.areas.pop(i)
            self._areas_changed()

    def _areas_changed(self):
        self.active_scan._covered = None
        self._changed()

    def merge_crops(self):
        """Turn all crops of this scan into one - or split a sheet into single images again."""
        b = self.active_scan
        if not b or not b.done:
            return
        da = [t for t in self.crops if t.scan_item is b]
        if len(da) > 1:
            f = core.merge_detections([core.detection_from_frame(t.frame, t.detection.bg) for t in da])
            f.margin = da[0].detection.margin
            n = Crop(b, f, da[0].types, f.frame("edge"))
            n.quarters, n.comment = da[0].quarters, da[0].comment
            self.crops[self.crops.index(da[0])] = n
            self.crops = [t for t in self.crops if t not in da]
            self.active = n
            self.saved = False
            self._refresh_all()
        else:
            b.sheet = not b.sheet
            self._reread(b)

    def align_to_line(self, w):
        if self.active:
            before = self.active.frame.angle
            self.active.rotate_to(before + (w - before + 45) % 90 - 45, self.e)
            self._changed()

    def _angle_typed(self, w):
        if not self.locked and self.active:
            self.active.rotate_to(w, self.e)
            self._changed()

    def fine_rotate(self, d):
        if self.active:
            self.active.rotate_to(self.active.frame.angle + d, self.e)
            self._changed()

    def quarters(self, d):
        if self.active:
            self.active.quarters = (self.active.quarters + d) % 4
            self._changed()

    def quarters_to_all(self):
        if self.active:
            for t in self.crops:
                t.quarters = self.active.quarters
            self._changed()

    def _mode_changed(self, _i):
        if self.active:
            t, m = self.active, self.c_mode.currentData()
            if t.crop_mode == "manual" and m != "manual" and t.detection.inner_box == t.detection.outer_box:
                t.detection = self._detection_like(t)         # drawn by hand: the frame itself is the edge
            t.crop_mode = m
            t.compute(self.e)
            self._changed()

    @staticmethod
    def _detection_like(t):
        f = core.detection_from_frame(t.frame, t.detection.bg)
        f.margin = t.detection.margin
        f.round_shape = t.detection.round_shape
        return f

    def _corners_changed(self, _i):
        if self.active:
            self.active.corners = self.c_corners.currentData()
            self._changed()

    def _px(self, n):
        if self.locked or not self.active:
            return
        m = self.active.effective_mode(self.e)
        if m == "full_bleed":
            self.active.trim = n
        elif m == "background":
            self.active.margin = n
        self.active.compute(self.e)
        self._changed()

    def whole_scan(self):
        if self.active:
            W, H = self.active.scan_item.dims
            self.active.detection.angle = 0.0
            self.active.frame = Frame(W / 2, H / 2, W, H)
            self.active.by_hand()
            self._changed()

    def new_crop(self, r, types=(), quarters=None):
        bg = self.active.detection.bg if self.active else None
        t = Crop(self.active_scan, core.detection_from_frame(r, bg), types, r)
        t.detection.margin = next((x.detection.margin for x in self.crops if x.scan_item is self.active_scan), 0)
        t.corners = self.active.corners if self.active else None
        t.colour = dict(self.active.colour) if self.active and self.active.colour else None
        t.quarters = (self.active.quarters if self.active else 0) if quarters is None else quarters
        i = self.crops.index(self.active) + 1 if self.active in self.crops else len(self.crops)
        self.crops.insert(i, t)
        self.active = t
        self.saved = False
        self._refresh_all()
        return t

    def half_crop(self, page):
        t = self.active
        if not t:
            return
        r = t.frame
        u, v = r.axes()
        right = [u, -v, -u, v][t.quarters % 4]      # direction in the scan that is right in the finished image
        breadth = r.w if t.quarters % 2 == 0 else r.h
        m = np.array([r.cx, r.cy]) + right * page * breadth / 4
        n = Frame(float(m[0]), float(m[1]), r.w / (2 if t.quarters % 2 == 0 else 1),
                   r.h / (2 if t.quarters % 2 else 1), r.angle)
        self.new_crop(n, [x for x in ("Front", "Booklet") if x == "Front" or x in t.types] if page > 0 else
                              [x for x in ("Booklet",) if x in t.types])

    def duplicate(self):
        if self.active:
            t, r = self.active, self.active.frame
            n = self.new_crop(Frame(r.cx, r.cy, r.w, r.h, r.angle), t.types)
            n.detection = core.Detection(**vars(t.detection))
            n.crop_mode, n.trim, n.margin, n.comment = t.crop_mode, t.trim, t.margin, t.comment
            n.ratio, n.ratio_name, n.ratio_extend = t.ratio, t.ratio_name, t.ratio_extend
            self._refresh_all()

    def remove_crop(self):
        if self.active in self.crops:
            i = self.crops.index(self.active)
            b = self.active.scan_item
            self.crops.pop(i)
            self.active = next((t for t in self.crops if t.scan_item is b), None)
            self.saved = False
            self._refresh_all()

    def _toggle_type(self, t, included):
        if self.active:
            self.active.types = [x for x in core.MB_TYPES if (x in self.active.types or x == t) and (included or x != t)]
            self.active.compute(self.e)
            self.saved = False
            self._refresh_all()

    def _comment_changed(self, s):
        if self.active:
            self.active.comment = s
            self.saved = False
            self._refresh_all()

    # --- Release and folder
    def load_release(self):
        m = re.search(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", self.f_url.text().lower())
        if not m:
            self.statusBar().showMessage("This is not a MusicBrainz release link.", 6000)
            return
        self.b_load.setEnabled(False)
        a = Job(fetch_release, m.group())
        a.s.done.connect(lambda r, a=a: (Job.pending.discard(a), self._release_loaded(r)))
        a.s.error_text.connect(lambda t, a=a: (Job.pending.discard(a), self.b_load.setEnabled(True),
                                           QMessageBox.warning(self, "MusicBrainz", t)))
        self.pool.start(a, 2)

    def _release_loaded(self, r):
        self.b_load.setEnabled(True)
        self.release = r
        for k, f in self.f_rel.items():
            f.setText(r.get(k, ""))
        self.folder_by_hand = False
        self._refresh_all()

    def _release_edited(self):
        if not self.locked:
            self._refresh_all()

    def _folder_typed(self, _t):
        self.folder_by_hand = True
        self._show_target()

    def _auto_folder(self):
        self.folder_by_hand = False
        self._show_target()

    def target_folder(self):
        place = self.e["target"] or (os.path.dirname(self.scans[0].file_path) if self.scans else "")
        return os.path.join(place, core.clean_name(self.f_folder.text()) or "Cropped") if place else ""

    def upload(self):
        QDesktopServices.openUrl(QUrl(f"https://musicbrainz.org/release/{self.release['mbid']}/add-cover-art"))
        if os.path.isdir(self.target_folder()):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.target_folder()))

    def _show_target(self):
        self.b_upload.setEnabled(bool(self.release.get("mbid")))
        if not self.folder_by_hand:
            n = core.clean_name(core.fill_pattern(self.e["folder"], self.vals())) or "Cropped"
            if self.f_folder.text() != n:
                self.f_folder.setText(n)
        self.t_target.setText("Saves to: " + (self.target_folder() or "– load scans first –"))

    def choose_target(self):
        d = QFileDialog.getExistingDirectory(self, "Location", self.e["target"] or self.e["last_folder"])
        if d:
            self.e["target"] = os.path.normpath(d)
            self._remember()
            self._show_target()

    def target_beside(self):
        self.e["target"] = ""
        self._remember()
        self._show_target()

    # --- Saving
    def save_clicked(self):
        na = self.names()
        if not na or self.progress_bar.isVisible():
            return
        without = sum(not t.types for t in na)
        if without and not self._ask(f"{without} image(s) have no MusicBrainz type yet and will be named by their number only. "
                                    "Save anyway?"):
            return
        if self.e["overview"] and not self.overview(True):
            return
        folder = self.target_folder()
        jobs = {}
        for t, n in na.items():
            r = t.frame
            jobs.setdefault((t.scan_item.file_path, t.scan_item.page), (t.scan_item.file_path, t.scan_item.page, list(t.scan_item.areas), []))[3].append((Frame(r.cx, r.cy, r.w, r.h, r.angle), t.quarters, t.detection.bg, n,
                                                                       t.scan_border(), t.corners or self.e["corners"], t.effective_colour()))
        self.progress_bar.setRange(0, len(na))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.a_save.setEnabled(False)
        a = Job(save_all, list(jobs.values()), folder, self.e["jpeg"], self.e["format"], self.e["originals"], None)
        a.a = a.a[:-1] + (a.s.history_step.emit,)
        a.s.history_step.connect(lambda i, n: (self.progress_bar.setValue(i), self.statusBar().showMessage(f"Saved: {n}")))
        a.s.done.connect(lambda r, a=a: (Job.pending.discard(a), self._saved(*r)))
        a.s.error_text.connect(lambda t, a=a: (Job.pending.discard(a), self._saved(folder, [], [t])))
        self.pool.start(a, 3)

    def _saved(self, folder, done, error_text):
        self.progress_bar.hide()
        self._show_count(len(self.names()))
        self.statusBar().showMessage(f"{len(done)} images saved to {folder}")
        if error_text:
            QMessageBox.warning(self, "Please note",
                                f"{len(done)} images saved. Notes:\n\n" + "\n".join(error_text[:15]))
        else:
            self.saved = True
            self._save_session()
        if done and self.e["open_after"]:
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def closeEvent(self, ev):
        if self.progress_bar.isVisible():
            QMessageBox.information(self, "MBscancrop", "Still saving. Please wait a moment.")
            return ev.ignore()
        self.canvas.drag = None
        self._check_state()          # the next start offers what is not saved
        self.state_timer.stop()
        self.pool.clear()
        self.pool.waitForDone(8000)
        ev.accept()


def report_error(art, val, trace):
    """Show and write down unexpected errors instead of vanishing silently."""
    text = "".join(traceback.format_exception(art, val, trace))
    log = os.path.join(os.path.dirname(settings_path()), "error.txt")
    try:
        with open(log, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n") + text + "\n")
    except OSError:
        pass
    QMessageBox.critical(None, "MBscancrop", f"Unexpected error: {val}\n\nDetails are in\n{log}")


def paths_from_command_line(row_text):
    """Files from the call `cmd /c ""...Start.bat" a.jpg "b c.jpg""` that Explorer builds when dropping onto Start.bat.

    Explorer only puts names with spaces in quotes. Characters like & would count as a command
    within the batch file itself, so the line is only taken apart here.
    """
    m = re.search(r'start\.bat"?', row_text, re.I)
    if not m:
        return []
    return [a or b for a, b in re.findall(r'"([^"]+)"|([^\s"]+)', row_text[m.end():])]


class Channel(QLocalServer):
    """Limits the program to one window: a second start hands its files over to the first."""

    NAME = "MBscancrop-" + hashlib.sha256(settings_path().encode()).hexdigest()[:16]

    @classmethod
    def hand_over(cls, paths):
        s = QLocalSocket()
        s.connectToServer(cls.NAME)
        if not s.waitForConnected(500):
            return False
        s.write(json.dumps([os.path.abspath(p) for p in paths]).encode() + b"\n")
        ok = s.waitForBytesWritten(3000) and s.waitForReadyRead(8000)
        s.disconnectFromServer()
        return ok

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main_window = main_window
        self.setSocketOptions(QLocalServer.UserAccessOption)
        self.removeServer(self.NAME)
        self.listen(self.NAME)
        self.newConnection.connect(self._new_connection)

    def _new_connection(self):
        s = self.nextPendingConnection()
        s.disconnected.connect(s.deleteLater)
        s.readyRead.connect(lambda: self._read(s))
        if s.canReadLine():
            self._read(s)

    def _read(self, s):
        if not s.canReadLine():
            return
        try:
            paths = [p for p in json.loads(bytes(s.readLine()).decode()) if isinstance(p, str)]
        except ValueError:
            return
        s.write(b"ok")
        s.flush()
        f = self.main_window
        f.setWindowState(f.windowState() & ~Qt.WindowMinimized)
        f.raise_()
        f.activateWindow()
        QTimer.singleShot(0, lambda: f.add_files(paths))


def main():
    app = QApplication(sys.argv)
    sys.excepthook = report_error
    app.setOrganizationName("")
    app.setApplicationName("MBscancrop")
    app.setStyle("Fusion")
    paths = sys.argv[1:] or paths_from_command_line(os.environ.get("MBSCANCROP_COMMAND_LINE", ""))
    if Channel.hand_over(paths):
        return 0
    PROFILES.update(load_profiles())
    f = Window()
    f.channel = Channel(f)
    f.show()

    def begin():
        f.offer_session()          # also when started with files, otherwise the old session would be overwritten
        if paths:
            f.add_files(paths)
    QTimer.singleShot(0, begin)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
