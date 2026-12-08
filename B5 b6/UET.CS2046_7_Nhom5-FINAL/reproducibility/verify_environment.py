"""Kiểm tra phiên bản thư viện đang cài == requirements-smoke.txt. Thoát mã 1 nếu lệch."""
import re
import sys
from importlib import metadata
from pathlib import Path

req = Path(__file__).with_name("requirements-smoke.txt")
bad = []
for line in req.read_text(encoding="utf-8").splitlines():
    line = line.split("#")[0].strip()
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)$", line)
    if not m:
        continue
    name, want = m.groups()
    try:
        got = metadata.version(name)
    except metadata.PackageNotFoundError:
        got = "(chưa cài)"
    flag = "OK " if got == want else "LỆCH"
    print(f"[{flag}] {name:18s} cần {want:8s} | đang có {got}")
    if got != want:
        bad.append(name)
v = sys.version_info
print(f"Python {v.major}.{v.minor}.{v.micro}", "(OK)" if (v.major, v.minor) >= (3, 11) else "(CẦN >= 3.11)")
if bad or (v.major, v.minor) < (3, 11):
    sys.exit("MÔI TRƯỜNG KHÔNG KHỚP requirements-smoke.txt: " + ", ".join(bad))
print("MÔI TRƯỜNG KHỚP")
