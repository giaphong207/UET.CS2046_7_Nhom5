"""Nhúng code/runlog.py vào b2_b3_pipeline.py và b4_feature_selection.py để mỗi script CHẠY ĐƯỢC MỘT MÌNH
(Kaggle/Colab notebook: dán 1 file vào 1 ô, không có runlog.py bên cạnh).
  python tools/embed_runlog.py          # ghi/cập nhật khối nhúng
  python tools/embed_runlog.py --check  # thoát 1 nếu khối nhúng lệch runlog.py (dùng trong test)"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "code" / "runlog.py").read_text(encoding="utf-8")
assert "'''" not in SRC
BEGIN = "# >>> BEGIN EMBEDDED runlog (sinh tu dong boi tools/embed_runlog.py; KHONG sua tay) >>>"
END = "# <<< END EMBEDDED runlog <<<"
BLOCK = f"""{BEGIN}
_RUNLOG_SRC = r'''{SRC}'''
try:
    import runlog  # noqa: F401  (co code/runlog.py ben canh)
except ModuleNotFoundError:   # chay 1 file duy nhat (Kaggle/Colab): dung ban nhung san
    import sys as _sys
    import types as _types
    runlog = _types.ModuleType("runlog")
    exec(compile(_RUNLOG_SRC, "runlog(embedded)", "exec"), runlog.__dict__)
    _sys.modules["runlog"] = runlog
{END}
"""
TARGETS = {"b2_b3_pipeline.py": ("before", "from runlog import idx_digest"),
           "b4_feature_selection.py": ("after_line", "CODE_VERSION =")}
rx = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\n", re.S)


def render(text, mode, anchor):
    if rx.search(text):
        return rx.sub(lambda m: BLOCK, text, count=1)
    lines = text.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.startswith(anchor):
            lines.insert(i if mode == "before" else i + 1, BLOCK)
            return "".join(lines)
    raise SystemExit(f"không thấy anchor {anchor!r}")


bad = []
for name, (mode, anchor) in TARGETS.items():
    p = ROOT / "code" / name
    old = p.read_text(encoding="utf-8")
    new = render(old, mode, anchor)
    if "--check" in sys.argv:
        if new != old:
            bad.append(name)
    elif new != old:
        p.write_text(new, encoding="utf-8")
        print(f"[embed] cập nhật {name}")
if bad:
    sys.exit(f"khối nhúng lệch runlog.py ở: {bad} -> chạy `python tools/embed_runlog.py`")
