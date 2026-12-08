"""Kiểm tra OFFLINE (không cần CSV) archive split chung: hash file, kích thước, rời nhau, phủ đủ 0..253679,
và hash chuẩn hóa khớp manifest. Việc đối chiếu với CSV thật do shared_splits/verify_shared_split.py làm."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "shared_splits" / "shared_split_indices.npz"
MAN = ROOT / "shared_splits" / "shared_split_manifest.json"
ARCHIVE_SHA = "26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"
SIZES = {"train": 177576, "validation": 38052, "test": 38052}
N = 253680


def h_arr(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()


errs = []
sha = hashlib.sha256(NPZ.read_bytes()).hexdigest()
if sha != ARCHIVE_SHA:
    errs.append(f"sha256 archive {sha[:16]}... != {ARCHIVE_SHA[:16]}...")
z = np.load(NPZ)
man = json.loads(MAN.read_text(encoding="utf-8"))["normalized_array_sha256"]
allp = []
for k, n in SIZES.items():
    a = z[k]
    if a.shape != (n,):
        errs.append(f"{k}: kích thước {a.shape} != ({n},)")
    if h_arr(a) != man[k]:
        errs.append(f"{k}: hash chuẩn hóa không khớp manifest")
    allp.append(a)
cat = np.concatenate(allp)
if len(np.unique(cat)) != N or cat.min() != 0 or cat.max() != N - 1:
    errs.append("3 phần không rời nhau/không phủ đủ 0..253679")
for e in errs:
    print("[LỖI]", e)
if errs:
    sys.exit(1)
print(f"[OK] archive split chung hợp lệ: sha256={sha[:16]}..., 177.576/38.052/38.052, rời nhau, phủ đủ {N:,} dòng.")
