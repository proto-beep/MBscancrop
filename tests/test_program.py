"""Checks image core and program with generated scans; for the call see .github/workflows/test.yml"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

T = tempfile.mkdtemp()
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["MBSCANCROP_CONFIG"] = os.path.join(T, "settings")
PROGRAM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "program")
sys.path.insert(0, PROGRAM)

import cv2                                                              # noqa: E402
import numpy as np                                                      # noqa: E402
from PIL import Image                                                   # noqa: E402

import scan_core as core                                                # noqa: E402
import MBscancrop as S                                                  # noqa: E402
import scanner_profile as charts                                        # noqa: E402

# --- generated scan: printed square 120 × 120 mm at 200 dpi, rotated by 3°, on a bright background
rng = np.random.default_rng(5)
k = 200 / 25.4
scan_item = np.clip(np.full((2200, 1600, 3), 236.0) + rng.normal(0, 1.2, (2200, 1600, 3)), 0, 255).astype(np.uint8)
pattern = cv2.resize(rng.integers(20, 150, (12, 12, 3), np.uint8), (945, 945), interpolation=cv2.INTER_CUBIC)
M = cv2.getRotationMatrix2D((472, 472), -3, 1)
M[:, 2] += (300, 500)
scan_item = np.where(cv2.warpAffine(np.full((945, 945), 255, np.uint8), M, (1600, 2200))[..., None] > 127,
                cv2.warpAffine(pattern, M, (1600, 2200)), scan_item)
scans = os.path.join(T, "Yours & mine! folder")
os.makedirs(scans)
source = os.path.join(scans, "a&b 1.png")
Image.fromarray(scan_item).save(source, dpi=(200, 200))
checksum = hashlib.sha256(open(source, "rb").read()).hexdigest()

s = core.load_scan(source)
f, = core.detect(s)
r = f.frame("edge")
assert abs(r.angle - 3) < 0.15 and abs(r.w / k - 120) < 0.6 and abs(r.h / k - 120) < 0.6, r
assert core.matching_formats(r.w / k, r.h / k)[0][1] == "Booklet or front"
print("Detection ok")

# --- Redaction: two scans that differ only below the area give the same file
out = []
for i in range(2):
    b = scan_item.copy()
    b[900:950, 700:800] = 255 * i
    p = os.path.join(T, f"s{i}.png")
    Image.fromarray(b).save(p)
    core.save_crop(core.load_scan(p), r, 0, p + "_out.png", f.bg, "original", [(core.Frame(750, 925, 140, 90), "black")])
    out.append(open(p + "_out.png", "rb").read())
assert out[0] == out[1]
print("Redaction ok")

# --- Colour chart: drawn from the built-in values, distorted like a scanner, found and corrected again
ref = charts.built_in()["ColorChecker Classic, since November 2014"]
layout = charts.layouts(ref)[0]
true = {i: charts._encode(charts.XYZ_TO_RGB @ v) for i, v in ref.items()}
bed = np.full((900, 700, 3), 235, np.uint8)
for i, x, y in layout[2]:
    px, py = int(120 + x * 70), int(200 + y * 70)
    cv2.rectangle(bed, (px - 28, py - 28), (px + 28, py + 28), tuple(int(round(v * 255)) for v in true[i]), -1)
bed = cv2.warpAffine(bed, cv2.getRotationMatrix2D((350, 450), 1.5, 1), (700, 900), borderValue=(235, 235, 235))
bed = np.rot90(np.round(255 * (bed / 255) ** 1.15 * [1, 0.95, 0.88]).astype(np.uint8), 1).copy()
corners, layout, match = charts.find_chart(bed, ref)
profile = charts.create(core.Scan("", bed, "png", "RGB", {}), ref, corners, layout)
assert match > 0.97 and profile["before"] > 5 and profile["after"] < 2, (match, profile["before"], profile["after"])
fixed = core.apply_colour(bed, "RGB", [profile])
assert fixed.shape == bed.shape and core.apply_colour(bed, "RGB", []) is bed
print("Colour chart ok")

# --- The call that Explorer builds when files are dropped onto Start.bat
for row_text, expected in (
        (r'C:\WINDOWS\system32\cmd.exe /c ""C:\My folder\Start.bat" C:\a&b.jpg "C:\with space!.jpg""', [r"C:\a&b.jpg", r"C:\with space!.jpg"]),
        (r'C:\WINDOWS\system32\cmd.exe /c ""C:\x\Start.bat" "D:\Scans 1""', [r"D:\Scans 1"]),
        (r'C:\WINDOWS\system32\cmd.exe /c ""C:\x\Start.bat" "', []), ("cmd.exe", []), ("", [])):
    assert S.paths_from_command_line(row_text) == expected, row_text
print("Command line ok")

# --- Start the program; a second start hands its file over to the first window
second = os.path.join(scans, "two.png")
Image.fromarray(np.rot90(scan_item).copy()).save(second, dpi=(200, 200))
script = os.path.join(PROGRAM, "MBscancrop.py")
first = subprocess.Popen([sys.executable, script, source])
try:
    def session(n):
        finish = time.time() + 120
        while time.time() < finish:
            assert first.poll() is None, "program has ended"
            try:
                d = json.load(open(S.session_path(), encoding="utf-8"))
                if len(d["crops"]) == n:
                    return d
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        raise AssertionError("session is not complete")
    session(1)
    assert subprocess.run([sys.executable, script, second], timeout=60).returncode == 0
    assert [b["file_path"] for b in session(2)["scans"]] == [source, second]
finally:
    first.kill()
    first.wait()
assert hashlib.sha256(open(source, "rb").read()).hexdigest() == checksum
print("One window ok, original unchanged")
