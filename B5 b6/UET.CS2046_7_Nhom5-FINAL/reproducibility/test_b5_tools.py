"""Kiểm thử ÂM cho check_dev_run.py và check_approval.py: công cụ phải BẮT được gian lận kể cả khi kẻ sửa đã tính lại mọi hash.
Cần biến môi trường B5_DEV_DIR (thư mục DEV tổng hợp), B5_DEV_SPLIT, B5_DEV_LABELS (do smoke_test.sh sinh)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
DEV = os.environ.get("B5_DEV_DIR")
pytestmark = pytest.mark.skipif(not DEV, reason="cần B5_DEV_DIR (smoke_test.sh tự đặt)")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rehash(d):
    """Mô phỏng kẻ gian TÍNH LẠI mọi hash để qua mặt lớp toàn vẹn."""
    lock = json.loads((d / "selection_lock.json").read_text())
    for n in lock["artifacts"]:
        if (d / n).is_file():
            lock["artifacts"][n] = sha(d / n)
    (d / "selection_lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True))
    inv = {p.name: sha(p) for p in sorted(d.iterdir()) if p.is_file() and p.name not in ("artifact_inventory.json", "manifest.json")}
    (d / "artifact_inventory.json").write_text(json.dumps(inv, indent=2, sort_keys=True))
    m = json.loads((d / "manifest.json").read_text())
    m.update(artifact_sha256=inv, artifact_inventory_sha256=sha(d / "artifact_inventory.json"), selection_lock_sha256=sha(d / "selection_lock.json"))
    (d / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True))


def run(d, *extra):
    cmd = [sys.executable, str(HERE / "check_dev_run.py"), "--dev-dir", str(d), "--split", os.environ["B5_DEV_SPLIT"],
           "--labels", os.environ["B5_DEV_LABELS"], *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr          # gồm stderr để thấy Traceback


@pytest.fixture
def d(tmp_path):
    t = tmp_path / "dev"
    shutil.copytree(DEV, t)
    return t


def test_clean_run_passes(d):
    code, out = run(d)
    assert code == 0, out


def test_catches_changed_final_even_if_hashes_recomputed(d):
    s = json.loads((d / "selection.json").read_text())
    s["final_model"] = "B1" if s["final_model"] != "B1" else "B2"
    (d / "selection.json").write_text(json.dumps(s, indent=2, sort_keys=True))
    rehash(d)
    code, out = run(d)
    assert code != 0 and "FINAL tính lại" in out and "[LỖI] FINAL" in out


def test_catches_changed_reduced_even_if_hashes_recomputed(d):
    s = json.loads((d / "selection.json").read_text())
    s["reduced_model"] = "A2" if s["reduced_model"] != "A2" else "A3-15"
    (d / "selection.json").write_text(json.dumps(s, indent=2, sort_keys=True))
    rehash(d)
    code, out = run(d)
    assert code != 0 and "[LỖI] REDUCED" in out


def test_catches_tampered_predictions_even_if_hashes_recomputed(d):
    z = dict(np.load(d / "validation_predictions.npz"))
    z["B3"] = np.clip(z["B3"][::-1].copy(), 0, 1)
    np.savez_compressed(d / "validation_predictions.npz", **z)
    rehash(d)
    code, out = run(d)
    assert code != 0 and "[LỖI] AP tính lại" in out


def test_catches_tampered_cv_score_even_if_hashes_recomputed(d):
    import pandas as pd
    cv = pd.read_csv(d / "cv_results.csv")
    cv.loc[cv.model == "B3", "mean_cv_ap"] += 0.05
    cv.to_csv(d / "cv_results.csv", index=False)
    rehash(d)
    code, out = run(d)
    assert code != 0 and "[LỖI] mean_cv_ap" in out


def test_catches_edit_without_rehash(d):
    (d / "cv_results.csv").write_text((d / "cv_results.csv").read_text() + "\n")
    code, out = run(d)
    assert code != 0 and "[LỖI] mọi file trong inventory" in out


def test_catches_test_file_and_unknown_file(d):
    (d / "test_metrics.csv").write_text("model,ap\nB3,0.5\n")
    code, out = run(d)
    assert code != 0 and "[LỖI] không có file mang tên 'test'" in out and "[LỖI] không có file lạ" in out


def test_catches_heldout_flag(d):
    m = json.loads((d / "manifest.json").read_text())
    m["held_out_prediction_performed"] = True
    (d / "manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True))
    code, out = run(d)
    assert code != 0 and "[LỖI] manifest: không có dự đoán" in out


def test_official_rejects_synthetic_run(d):
    code, out = run(d, "--official")
    assert code != 0 and "[LỖI] dataset_sha256 == CSV Kaggle gốc" in out
    # phải TỪ CHỐI có kiểm soát (chạy hết mọi kiểm tra), không được crash giữa chừng
    assert "Traceback" not in out and "KẾT LUẬN: KHÔNG ĐẠT" in out and "audit: 253.680 dòng, 21 đặc trưng" in out


def test_official_branch_runs_to_completion_with_real_sized_audit(d):
    """Hồi quy: dataset_audit.json thật có `features` là SỐ NGUYÊN (21) và rows=253680 -> nhánh --official trước đây crash (len(int))
    mà dữ liệu giả không bao giờ chạm tới vì phép `and` dừng sớm ở rows != 253680."""
    a = json.loads((d / "dataset_audit.json").read_text())
    assert isinstance(a["features"], int)
    a["rows"] = 253680
    (d / "dataset_audit.json").write_text(json.dumps(a, indent=2, sort_keys=True))
    rehash(d)
    code, out = run(d, "--official")
    assert "Traceback" not in out and "[OK] audit: 253.680 dòng, 21 đặc trưng" in out and "KẾT LUẬN" in out


# ------------------------------------------------------------------ check_approval
SUBJ = HERE / "expected_authorization_subject.json"


def approval(tmp_path, **over):
    a = {"status": "APPROVED", "approver": "Nguoi Duyet", "approved_at": "2026-11-30T09:00:00+07:00",
         "reference": "bien-ban-nhom-01", "decisions_approved": True, "subject": json.loads(SUBJ.read_text())}
    a.update(over)
    p = tmp_path / "a.json"
    p.write_text(json.dumps(a))
    return p


def chk_approval(p, *extra):
    r = subprocess.run([sys.executable, str(HERE / "check_approval.py"), "--approval", str(p), *extra], capture_output=True, text=True)
    return r.returncode, r.stdout


def test_valid_approval_passes(tmp_path):
    assert chk_approval(approval(tmp_path))[0] == 0


@pytest.mark.parametrize("over,needle", [
    ({"status": "PENDING"}, "APPROVED"),
    ({"decisions_approved": False}, "decisions_approved"),
    ({"approved_at": "2026-11-30 09:00"}, "ISO 8601"),
    ({"approved_at": "2026-11-30T09:00:00"}, "múi giờ"),
    ({"reference": ""}, "reference"),
])
def test_invalid_approval_fails(tmp_path, over, needle):
    code, out = chk_approval(approval(tmp_path, **over))
    assert code != 0 and needle in out


def test_approval_bound_to_exact_subject(tmp_path):
    s = json.loads(SUBJ.read_text())
    s["protocol_sha256"] = "0" * 64
    code, out = chk_approval(approval(tmp_path, subject=s))
    assert code != 0 and "protocol_sha256" in out


def test_approver_must_not_be_author(tmp_path):
    code, out = chk_approval(approval(tmp_path, approver="Hung"), "--author", "hung")
    assert code != 0 and "tác giả" in out


# ------------------------------------------------------------------ compare_dev_runs
def cmp_runs(d1, d2):
    r = subprocess.run([sys.executable, str(HERE / "compare_dev_runs.py"), str(d1), str(d2)], capture_output=True, text=True)
    return r.returncode, r.stdout


@pytest.fixture
def pair(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    shutil.copytree(DEV, a)
    shutil.copytree(DEV, b)
    return a, b


def test_identical_runs_compare_ok(pair):
    assert cmp_runs(*pair)[0] == 0


def test_allowed_nondeterminism_is_tolerated(pair):
    """run_id, thời gian fit và nhiễu 1e-16 của điểm dự đoán là những khác biệt hợp lệ."""
    import pandas as pd
    a, b = pair
    s = json.loads((b / "selection.json").read_text())
    s["run_id"] = "another-run"
    for fam in s["selected_configs"].values():
        fam["refit_seconds"] = 123.0
    (b / "selection.json").write_text(json.dumps(s, indent=2, sort_keys=True))
    cv = pd.read_csv(b / "cv_results.csv")
    cv["fold_0_fit_seconds"] += 0.5
    cv.to_csv(b / "cv_results.csv", index=False)
    z = dict(np.load(b / "validation_predictions.npz"))
    z["B2"] = np.clip(z["B2"] + 1e-16, 0, 1)
    np.savez_compressed(b / "validation_predictions.npz", **z)
    code, out = cmp_runs(a, b)
    assert code == 0, out


@pytest.mark.parametrize("what", ["prob_1e-6", "cv_mean_1e-9", "final_model", "extra_file", "threshold_file"])
def test_real_differences_are_caught(pair, what):
    import pandas as pd
    a, b = pair
    if what == "prob_1e-6":
        z = dict(np.load(b / "validation_predictions.npz"))
        z["B3"] = np.clip(z["B3"] + 1e-6, 0, 1)
        np.savez_compressed(b / "validation_predictions.npz", **z)
    elif what == "cv_mean_1e-9":
        cv = pd.read_csv(b / "cv_results.csv")
        cv.loc[0, "mean_cv_ap"] += 1e-9
        cv.to_csv(b / "cv_results.csv", index=False)
    elif what == "final_model":
        s = json.loads((b / "selection.json").read_text())
        s["final_model"] = "B1" if s["final_model"] != "B1" else "B2"
        (b / "selection.json").write_text(json.dumps(s, indent=2, sort_keys=True))
    elif what == "extra_file":
        (b / "test_metrics.csv").write_text("x\n1\n")
    else:
        t = json.loads((b / "threshold_search.json").read_text())
        k = next(iter(t))
        t[k] = 0.123 if not isinstance(t[k], dict) else t[k]
        (b / "threshold_search.json").write_text(json.dumps(t, indent=2, sort_keys=True))
    code, out = cmp_runs(a, b)
    assert code != 0 and "[LỖI]" in out
