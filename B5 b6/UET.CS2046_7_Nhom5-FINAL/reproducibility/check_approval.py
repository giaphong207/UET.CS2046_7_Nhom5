"""Kiểm tra file approval DEV TRƯỚC khi chạy Kaggle (tránh phí một lần chạy dài vì file sai). Cài lại độc lập quy tắc của dev_v4.require_authorization.
  python reproducibility/check_approval.py --approval A4_DEV_APPROVAL.json [--subject reproducibility/expected_authorization_subject.json] [--author TEN]
Script KHÔNG tạo approval: người được ủy quyền tự điền template. Nếu truyền --author, approver không được trùng tác giả."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--approval", required=True)
ap.add_argument("--subject", default=str(Path(__file__).with_name("expected_authorization_subject.json")))
ap.add_argument("--author")
a = ap.parse_args()
approval = json.loads(Path(a.approval).read_text(encoding="utf-8"))
subject = json.loads(Path(a.subject).read_text(encoding="utf-8"))
errs = []
if approval.get("status") != "APPROVED":
    errs.append(f"status phải là APPROVED (đang {approval.get('status')!r})")
if approval.get("decisions_approved") is not True:
    errs.append("decisions_approved phải là true")
for k in ("approver", "approved_at", "reference"):
    v = approval.get(k)
    if not isinstance(v, str) or not v.strip() or v.strip().startswith(("TEN_", "ĐIỀN", "<")):
        errs.append(f"{k} phải là chuỗi thật, không phải placeholder")
try:
    if approval.get("approved_at"):
        d = datetime.fromisoformat(approval["approved_at"].replace("Z", "+00:00"))
        if d.tzinfo is None:
            errs.append("approved_at phải có múi giờ (ISO 8601)")
except ValueError:
    errs.append("approved_at không phải ISO 8601")
if approval.get("subject") != subject:
    diff = [k for k in set(subject) | set(approval.get("subject") or {}) if (approval.get("subject") or {}).get(k) != subject.get(k)]
    errs.append(f"subject không khớp chính xác subject kỳ vọng (khác ở: {diff})")
if a.author and approval.get("approver", "").strip().lower() == a.author.strip().lower():
    errs.append("approver trùng tác giả code: cần người được ủy quyền khác")
for e in errs:
    print("[LỖI]", e)
if errs:
    sys.exit(1)
print(f"[OK] approval hợp lệ cho subject (protocol {subject['protocol_sha256'][:8]}…, source {subject['source']['sha256'][:8]}…, scope {subject['scope']}).")
