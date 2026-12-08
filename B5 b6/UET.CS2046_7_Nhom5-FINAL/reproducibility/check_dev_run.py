"""Kiểm tra ĐỘC LẬP một thư mục kết quả A4 V4 DEV (chỉ train/validation). Không nạp mô hình (không unpickle).
  python reproducibility/check_dev_run.py --dev-dir DIR [--split NPZ] [--labels CSV_NHAN | --data CSV] [--official]

Lớp 1: toàn vẹn (inventory, lock, manifest, không có dấu vết test).   Lớp 2: tính lại từ validation_predictions.npz
(AP, ngưỡng F2, ma trận nhầm lẫn, chỉ số phụ, FINAL, REDUCED) và từ cv_results.csv (lưới, người thắng); đối chiếu split/fold.
--official: yêu cầu CSV chuẩn, archive split chuẩn, Python 3.13.18 và lock môi trường đã kiểm toán.
In digest của manifest.json: ĐĂNG ĐỘC LẬP vào nhóm ngay khi chạy xong (điều kiện provenance)."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CSV_SHA = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
ARCHIVE_SHA = "26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"
LOCK_SHA = "6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d"
CANDS = ["B1", "B2", "B3", "A2", "A3-15", "A3-10", "A3-5"]
FEATS = {"B1": 21, "B2": 21, "B3": 21, "A2": 21, "A3-15": 15, "A3-10": 10, "A3-5": 5}
GRID = np.linspace(0.01, 0.99, 199)

ap = argparse.ArgumentParser()
ap.add_argument("--dev-dir", required=True)
ap.add_argument("--split", help="archive split (npz) để kiểm row_index/fold; mặc định shared_splits nếu --official")
ap.add_argument("--labels", help="CSV 1 cột nhãn theo chỉ số dòng dữ liệu (QA)")
ap.add_argument("--data", help="CSV binary gốc (cột Diabetes_binary)")
ap.add_argument("--official", action="store_true")
a = ap.parse_args()
D = Path(a.dev_dir)
fails = 0


def chk(name, ok, detail=""):
    global fails
    print(f"[{'OK' if ok else 'LỖI'}] {name}" + (f": {detail}" if detail else ""))
    fails += (not ok)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- lớp 1: toàn vẹn
man = jl("manifest.json")
chk("manifest: scope DEV_TRAIN_VALIDATION_ONLY", man.get("scope") == "DEV_TRAIN_VALIDATION_ONLY")
flags = ["held_out_prediction_performed", "held_out_evaluation_performed", "test_derived_selection_performed", "official_a4_a5_test_complete"]
chk("manifest: không có dự đoán/đánh giá/chọn lọc dựa trên held-out", all(man.get(k) is False for k in flags), str({k: man.get(k) for k in flags}))
inv = jl("artifact_inventory.json")
chk("manifest.artifact_sha256 == inventory", man.get("artifact_sha256") == inv)
chk("hash inventory/selection_lock khớp manifest", sha(D / "artifact_inventory.json") == man.get("artifact_inventory_sha256")
    and sha(D / "selection_lock.json") == man.get("selection_lock_sha256"))
bad = [n for n, h in inv.items() if not (D / n).is_file() or sha(D / n) != h]
chk("mọi file trong inventory còn đúng hash", not bad, str(bad[:4]))
extra = sorted(p.name for p in D.iterdir() if p.is_file() and p.name not in inv and p.name not in ("artifact_inventory.json", "manifest.json"))
chk("không có file lạ ngoài inventory", not extra, str(extra))
lock = jl("selection_lock.json")
chk("selection_lock khớp inventory", all(inv.get(n) == h for n, h in lock.get("artifacts", {}).items()))
chk("không có file mang tên 'test'", not [p.name for p in D.iterdir() if "test" in p.name.lower()])
print("       manifest.json sha256 (ĐĂNG ĐỘC LẬP VÀO NHÓM):", sha(D / "manifest.json"))

# ---------------------------------------------------------------- split / nhãn / fold
split = None
sp = a.split or (str(ROOT / "shared_splits" / "shared_split_indices.npz") if a.official else None)
if sp:
    z = np.load(sp)
    split = {k: z[k] for k in ("train", "validation", "test")}
y_all = None
if a.data:
    y_all = pd.read_csv(a.data)["Diabetes_binary"].to_numpy().astype(int)
elif a.labels:
    y_all = pd.read_csv(a.labels).iloc[:, 0].to_numpy().astype(int)
P = np.load(D / "validation_predictions.npz")
row, yv = P["row_index"], P["y_true"].astype(int)
chk("validation_predictions: điểm hữu hạn trong [0,1]", all(np.isfinite(P[k]).all() and P[k].min() >= 0 and P[k].max() <= 1 for k in P.files if k not in ("row_index", "y_true")))
chk("A2 và A1 dùng cùng điểm (alias)", np.array_equal(P["A1"], P["A2"]))
if split:
    chk("row_index == tập validation của split (đúng thứ tự)", np.array_equal(row, split["validation"]))
    chk("row_index không giao với test", not np.intersect1d(row, split["test"]).size)
if y_all is not None and split:
    chk("y_true khớp nhãn thật", np.array_equal(yv, y_all[row]))
F = np.load(D / "cv_fold_indices.npz")
vals = [F[f"fold_{i}_validation"] for i in range(3)]
trs = [F[f"fold_{i}_train"] for i in range(3)]
union = np.sort(np.concatenate(vals))
chk("3 fold validation rời nhau và phủ đủ train", len(union) == len(np.unique(union)) and all(np.array_equal(np.sort(np.concatenate([t, v])), union) for t, v in zip(trs, vals)))
if split:
    chk("hợp các fold == train của split", np.array_equal(union, np.sort(split["train"])))
    if y_all is not None:
        ytr = y_all[split["train"]]
        ok = all(np.array_equal(split["train"][va], vals[i]) and np.array_equal(split["train"][tr], trs[i])
                 for i, (tr, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(ytr)), ytr)))
        chk("fold == StratifiedKFold(3, shuffle, seed 42) trên train theo thứ tự archive", ok)

# ---------------------------------------------------------------- lớp 2: tính lại
sel = jl("selection.json")
vm = pd.read_csv(D / "validation_metrics.csv").set_index("model")
models = [k for k in P.files if k not in ("row_index", "y_true")]
ap_re = {m: float(average_precision_score(yv, P[m])) for m in models}
chk("AP tính lại == selection.validation_ap", all(abs(ap_re[m] - sel["validation_ap"][m]) <= 1e-12 for m in models))
chk("AP/ROC-AUC tính lại == validation_metrics.csv", all(abs(ap_re[m] - vm.loc[m, "average_precision"]) <= 1e-12
    and abs(roc_auc_score(yv, P[m]) - vm.loc[m, "roc_auc"]) <= 1e-12 for m in models))


def conf(y, p, t):
    pred = (p >= t).astype(int)
    return (int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum()),
            int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum())), pred


def f2_at(y, p, t):
    (tn, fp, fn, tp), _ = conf(y, p, t)
    d = 5 * tp + 4 * fn + fp
    return 5 * tp / d if d else 0.0


thr_ok = met_ok = True
thr_re = {}
for m in models:
    curve = [f2_at(yv, P[m], t) for t in GRID]
    thr_re[m] = float(GRID[int(np.argmax(curve))])               # argmax = ngưỡng nhỏ nhất khi hòa chính xác
    thr_ok &= abs(thr_re[m] - sel["thresholds"][m]) <= 1e-12
    t_used = 0.5 if m == "A1" else thr_re[m]
    (tn, fp, fn, tp), pred = conf(yv, P[m], t_used)
    r = vm.loc[m]
    met_ok &= (int(r.tn), int(r.fp), int(r.fn), int(r.tp)) == (tn, fp, fn, tp) and abs(r.threshold - t_used) <= 1e-12
    met_ok &= abs(r.f1_macro - f1_score(yv, pred, average="macro", zero_division=0)) <= 1e-9
    met_ok &= abs(r.mcc - matthews_corrcoef(yv, pred)) <= 1e-9
    met_ok &= abs(r.f2 - f2_at(yv, P[m], t_used)) <= 1e-9
chk("ngưỡng F2 (lưới 199, hòa -> nhỏ nhất) tính lại == selection.thresholds", thr_ok)
chk("ma trận nhầm lẫn, F2, F1-macro, MCC tính lại == validation_metrics.csv", met_ok)

# chính sách FINAL / REDUCED tính lại theo quy tắc trong protocol (cài lại độc lập)
final_re = min(CANDS, key=lambda k: (-ap_re[k], FEATS[k], CANDS.index(k)))
elig = [k for k in (5, 10, 15) if ap_re["A2"] - ap_re[f"A3-{k}"] <= 0.01 + 1e-12]
reduced_re = f"A3-{min(elig)}" if elig else "A2"
chk("FINAL tính lại (AP cao nhất -> ít biến -> thứ tự)", final_re == sel["final_model"], f"{final_re} vs {sel['final_model']}")
chk("REDUCED tính lại (k nhỏ nhất thỏa AP(A2)-AP(k) <= 0,01+1e-12, không có -> A2)", reduced_re == sel["reduced_model"], f"{reduced_re} vs {sel['reduced_model']}")
chk("final_threshold == ngưỡng của mô hình FINAL", abs(sel["final_threshold"] - thr_re[sel["final_model"]]) <= 1e-12)
d21 = abs(ap_re["A3-21"] - ap_re["A2"])
print(f"[INFO] A3-21 (chỉ đối chứng) vs A2: |ΔAP| = {d21:.2e} (kỳ vọng ~0; không tham gia FINAL)")
chk("A3-21 không nằm trong ứng viên FINAL", "A3-21" not in sel["candidate_order"])

# lưới tuning
cv = pd.read_csv(D / "cv_results.csv")
rc = jl("runtime_config.json")
chk("cv_results: 10/10/12 cấu hình (tổng 32)", dict(cv.groupby("model").size()) == {"B1": 10, "B2": 10, "B3": 12} and len(cv) == 32)
ok_grid = ok_mean = ok_win = True
for fam in ("B1", "B2", "B3"):
    order = rc["grid_parameter_order"][fam]
    want = [dict(zip(order, c)) for c in itertools.product(*(rc["grid_values"][fam][p] for p in order))]
    sub = cv[cv.model == fam].reset_index(drop=True)
    ok_grid &= [json.loads(s) for s in sub.parameters] == want and list(sub.configuration_id) == [f"{fam}-{i:02d}" for i in range(len(want))]
    folds = sub[[f"fold_{i}_ap" for i in range(3)]].to_numpy()
    ok_mean &= bool(np.all(np.abs(folds.mean(axis=1) - sub.mean_cv_ap.to_numpy()) <= 1e-12))
    best = int(np.argmax(sub.mean_cv_ap.to_numpy()))            # argmax = cấu hình ĐẦU TIÊN khi hòa chính xác
    ok_win &= sel["selected_configs"][fam]["configuration_id"] == sub.configuration_id[best]
chk("lưới đúng thứ tự/giá trị theo protocol (khớp runtime_config)", ok_grid)
chk("mean_cv_ap == trung bình 3 fold (chưa làm tròn)", ok_mean)
chk("cấu hình thắng tính lại (CV-AP cao nhất, hòa -> đầu tiên) == selection.selected_configs", ok_win)
fs = pd.read_csv(D / "feature_selection_cv.csv")
chk("feature_selection_cv: 4 giá trị k x 3 fold = 12 dòng", len(fs) == 12 and sorted(set(fs.model)) == ["A3-10", "A3-15", "A3-21", "A3-5"])
fsets = jl("feature_sets.json")
chk("số đặc trưng: B1/B2/B3/A1/A2/A3-21 = 21; A3-k = k", all(len(fsets[k]) == (21 if not k.startswith("A3-") else int(k[3:])) for k in fsets))
repo_p = ROOT / "v4_support" / "protocol_v4.json"
if repo_p.is_file():
    chk("runtime_config.json == v4_support/protocol_v4.json (không lệch protocol)", rc == json.loads(repo_p.read_text(encoding="utf-8")))

# ---------------------------------------------------------------- official
if a.official:
    chk("dataset_sha256 == CSV Kaggle gốc", man.get("dataset_sha256") == CSV_SHA)
    chk("split_sha256 == archive split chung", man.get("split_sha256") == ARCHIVE_SHA)
    env = man.get("environment", {})
    chk("môi trường: Python 3.13.18 + lock 48 gói đã kiểm toán", env.get("python") == "3.13.18" and env.get("lock_sha256") == LOCK_SHA, str(env.get("python")))
    au = jl("dataset_audit.json")
    nfeat = au.get("features") if isinstance(au.get("features"), int) else len(au.get("features", []))
    chk("audit: 253.680 dòng, 21 đặc trưng", au.get("rows") == 253680 and nfeat == 21, f"{au.get('rows')} dòng, {nfeat} đặc trưng")
    chk("số mẫu: train 177.576, validation 38.052", len(union) == 177576 and len(row) == 38052)
    chk("manifest không phải chạy QA/synthetic", "synthetic" not in json.dumps(man.get("environment", {})).lower())
print("\nKẾT LUẬN:", "ĐẠT" if not fails else f"KHÔNG ĐẠT ({fails} mục)")
sys.exit(1 if fails else 0)
