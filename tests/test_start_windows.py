"""Windows only: starts Start.bat exactly as Explorer does when files are dropped onto it."""
import json
import os
import struct
import subprocess
import sys
import time
import zlib


def png(path, b=300, h=300):
    def chunk(kind, d):
        return struct.pack(">I", len(d)) + kind + d + struct.pack(">I", zlib.crc32(kind + d))
    rows = b"".join(b"\0" + bytes([200, 120, 60]) * b for _ in range(h))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", b, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.join(os.environ["RUNNER_TEMP"], "scans")
os.makedirs(folder, exist_ok=True)
names = ["a&b.png", "with space!.png", "z^100%.png"]
paths = [os.path.join(folder, n) for n in names]
for p in paths:
    png(p)
args = " ".join(f'"{p}"' if " " in p else p for p in paths)
line = f'{os.environ["COMSPEC"]} /c ""{os.path.join(root, "Start.bat")}" {args}"'
print(line, flush=True)
subprocess.run(line, stdin=subprocess.DEVNULL, timeout=900)
session = os.path.join(os.environ["MBSCANCROP_CONFIG"], "session.json")
finish = time.time() + 180
found = []
while time.time() < finish and len(found) < len(names):
    time.sleep(1)
    try:
        with open(session, encoding="utf-8") as f:
            found = sorted(os.path.basename(b["file_path"]) for b in json.load(f)["scans"])
    except (OSError, ValueError):
        pass
subprocess.run(["taskkill", "/f", "/im", "uvw.exe", "/t"], check=False)
print("loaded:", found)
sys.exit(0 if found == sorted(names) else 1)
