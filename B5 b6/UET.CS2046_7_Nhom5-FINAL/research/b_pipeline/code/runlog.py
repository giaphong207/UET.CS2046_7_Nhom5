"""Ghi log chạy: nhân đôi stdout ra file + cấu hình module logging + thu thập version môi trường.
Dùng chung cho b2_b3_pipeline.py và b4_feature_selection.py."""
import atexit
import importlib.metadata
import logging
import platform
import sys
import time
from pathlib import Path

_ACTIVE_FH = None
_ORIG_STDOUT = sys.stdout


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):          # fileno/encoding/... của luồng gốc (notebook, tqdm, xgboost...)
        return getattr(self.stream, name)


def collect_env_versions(packages=("numpy", "pandas", "scikit-learn", "xgboost",
                                   "imbalanced-learn", "scipy", "matplotlib", "joblib")):
    """Thu thập phiên bản Python, OS và đầy đủ thư viện cốt lõi để ghi vào log & lock."""
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in packages:
        try:
            env[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            env[pkg] = "not_installed"
    return env


def _close_log():
    global _ACTIVE_FH
    if isinstance(sys.stdout, _Tee):
        sys.stdout = _ORIG_STDOUT
    if _ACTIVE_FH is not None and not _ACTIVE_FH.closed:
        _ACTIVE_FH.flush()
        _ACTIVE_FH.close()
        _ACTIVE_FH = None


def setup_run_log(out_dir, tag, header=None):
    """Mở run_log_<tag>.txt (ghi nối tiếp), tee stdout an toàn (chống double-tee),
    bật logging và tự động ghi đầy đủ version thư viện. Trả về logger."""
    global _ACTIVE_FH
    _close_log()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = open(out_dir / f"run_log_{tag}.txt", "a", encoding="utf-8", buffering=1)
    _ACTIVE_FH = fh
    atexit.register(_close_log)

    fh.write(f"\n===== RUN {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
    sys.stdout = _Tee(_ORIG_STDOUT, fh)   # luồng hiện tại: ipykernel (notebook) hoặc console
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("pipeline")
    if header:
        for k, v in header.items():
            log.info("%s = %s", k, v)
    for k, v in collect_env_versions().items():
        log.info("env.%s = %s", k, v)
    return log


def file_sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def idx_digest(tr, va, te):
    """SHA-256 của 3 mảng chỉ số (train/val/test) -> kiểm tra B4 dùng đúng split của B2/B3."""
    import hashlib
    import numpy as np
    out = {}
    for k, a in (("train", tr), ("val", va), ("test", te)):
        out[k] = hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()
    return out


# ---------------------------------------------------------------------------
# FINAL = gói A (diabetes_research, A4 -> A5). Pipeline B chỉ là tham chiếu/đối chiếu ở pha DEV.
# ---------------------------------------------------------------------------
CANONICAL_DATA_SHA256 = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
CANONICAL_IDX_SHA256 = {   # = normalized_array_sha256 trong shared_splits/shared_split_manifest.json
    "train": "5ea5ac1de34615247c9e124d4a2fddf258ead135cd24bbebcf590ecf515d1b80",
    "val":   "56cb4605bdf7b9bf478978472c1f2328430094e5deeeeba7a2eb29a3df887431",
    "test":  "d9f140366835500bb3cf1b73776ea0a2d5d0851300209d4a1d5926ca3e97f08c",
}


def block_test_phase(phase):
    """Test chính thức chỉ chạy MỘT lần, ở A4 (gói A). Pha TEST của B bị khóa mặc định."""
    import os
    if phase == "test" and os.environ.get("B_ALLOW_TEST") != "1":
        raise SystemExit(
            "[ERROR] Pha TEST của pipeline B bị khóa: bản FINAL là gói A (A4 -> A5), test chỉ được "
            "đánh giá một lần ở đó. Pipeline B chỉ chạy B_PHASE=dev để đối chiếu validation. "
            "(Smoke test dùng dữ liệu giả: đặt B_ALLOW_TEST=1.)")


def check_canonical(data_sha256, ixd, tr=None, va=None, te=None):
    """Đối chiếu dữ liệu + split với bản chuẩn của nhóm (CSV Kaggle gốc + shared_splits).
    B_CANONICAL=1 -> sai là dừng. B_SHARED_NPZ=<đường dẫn npz> -> so từng phần tử với archive chung."""
    import os
    import numpy as np
    strict = os.environ.get("B_CANONICAL") == "1"
    ok_data = data_sha256 == CANONICAL_DATA_SHA256
    ok_idx = ixd == CANONICAL_IDX_SHA256
    print(f"[canonical] dữ liệu {'KHỚP' if ok_data else 'KHÁC'} bản chuẩn | split {'KHỚP' if ok_idx else 'KHÁC'} shared_splits")
    npz = os.environ.get("B_SHARED_NPZ")
    ok_npz = True
    if npz:
        z = np.load(npz)
        for k, a, key in (("train", tr, "train"), ("val", va, "validation"), ("test", te, "test")):
            if a is None or not np.array_equal(np.asarray(a), z[key]):
                ok_npz = False
        print(f"[canonical] so với {npz}: {'KHỚP từng phần tử' if ok_npz else 'KHÁC'}")
    if strict and not (ok_data and ok_idx and ok_npz):
        raise SystemExit("[ERROR] B_CANONICAL=1 nhưng dữ liệu/split không khớp bản chuẩn của nhóm.")
    if not (ok_data and ok_idx):
        print("[canonical] CẢNH BÁO: không phải dữ liệu/split chuẩn -> kết quả chỉ để thử nghiệm, KHÔNG dùng cho báo cáo.")
