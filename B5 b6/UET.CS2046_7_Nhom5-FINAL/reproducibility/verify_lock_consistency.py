"""requirements-smoke.txt (môi trường smoke của B5) phải KHÔNG mâu thuẫn với lock môi trường đã kiểm toán của A4 V4
(v4_support/requirements-lock.txt, Python 3.13.18). Gói chỉ có ở một phía (vd. imbalanced-learn cho pipeline B) chỉ được cảnh báo."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pins(path):
    d = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line.split("#")[0].strip())
        if m:
            d[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return d


final, lock = pins(Path(__file__).with_name("requirements-smoke.txt")), pins(ROOT / "v4_support" / "requirements-lock.txt")
bad = {k: (v, lock[k]) for k, v in final.items() if k in lock and lock[k] != v}
only = sorted(k for k in final if k not in lock)
print(f"[lock] {len(lock)} gói trong lock đã kiểm toán; {len(final)} gói ghim trong requirements-smoke.txt")
for k, (a, b) in bad.items():
    print(f"[LỆCH] {k}: requirements-smoke {a} != lock {b}")
if only:
    print(f"[INFO] chỉ có trong requirements-smoke (không có trong lock): {only}")
if bad:
    sys.exit(1)
print("[OK] mọi gói trùng tên đều cùng phiên bản với lock")
