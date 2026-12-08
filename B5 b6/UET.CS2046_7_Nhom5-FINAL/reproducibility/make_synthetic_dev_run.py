"""Sinh MỘT lần chạy A4 V4 DEV hoàn chỉnh trên dữ liệu GIẢ (đủ 32 cấu hình thật, đủ manifest/lock/inventory) để
kiểm thử check_dev_run.py. Các cổng canonical/môi trường được vá CHỈ trong tiến trình này; không dùng cho kết quả nghiên cứu.
  python reproducibility/make_synthetic_dev_run.py OUT_DIR [N_ROWS]"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from diabetes_research import dev_v4  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

out = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
rng = np.random.default_rng(42)
X = pd.DataFrame(rng.normal(size=(n, 21)), columns=[f"f{i}" for i in range(21)])
z = 1.2 * X.f0 + 0.8 * X.f3 - 0.6 * X.f5 + rng.normal(0, 1.3, n)
y = pd.Series((z > np.quantile(z, 0.86)).astype(int), name="Diabetes_binary")
tr, tmp = train_test_split(np.arange(n), test_size=0.30, stratify=y, random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=y.iloc[tmp], random_state=42)
splits = {"train": tr, "validation": va, "test": te}
work = Path(tempfile.mkdtemp())
data = work / "synthetic.csv"; data.write_text("synthetic fixture")
arch = work / "synthetic.npz"; np.savez(arch, **splits)
man = work / "synthetic.json"; man.write_text("{}")
dev_v4.CANONICAL_DATASET_SHA256 = dev_v4.sha256_file(data)
dev_v4.CANONICAL_ARCHIVE_SHA256 = dev_v4.sha256_file(arch)
dev_v4.verify_shared_split = lambda *a: (splits, {})
dev_v4.load_dataset = lambda *a: (X, y)
dev_v4.environment = lambda: {"python": "synthetic-QA", "packages": {"qa": "1"}, "lock_sha256": dev_v4.LOCK_HASH}
subject = dev_v4.subject()
auth = work / "authorization.json"
auth.write_text(json.dumps({"status": "APPROVED", "subject": subject, "approver": "QA-synthetic",
                            "approved_at": "2026-11-29T00:00:00+00:00", "reference": "synthetic QA only", "decisions_approved": True}))
dev_v4.run(data, arch, man, out, auth)
np.savez(out.parent / (out.name + "_split_for_check.npz"), **splits)     # chỉ để check_dev_run kiểm row_index, ngoài thư mục kết quả
y.to_csv(out.parent / (out.name + "_labels_for_check.csv"), index=False)
print(f"[synthetic-dev] xong: {out} ({n} dòng giả)")
