import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- CONFIG
SEED     = 42
N_FOLDS  = 3
N_BOOT   = 1000
FAST     = os.environ.get("B_FAST", "0") == "1"   # B_FAST=1: bo qua bootstrap (smoke test)
N_JOBS   = 2        # Kaggle: 2 CPU
OUT      = Path("report/results/B2_B3")   # CSV ket qua B2/B3 + idx_*.npy
OUT.mkdir(parents=True, exist_ok=True)
PLOTS    = Path("report/figures/B2_B3")  # bieu do B2/B3
PLOTS.mkdir(parents=True, exist_ok=True)

F_2L = "diabetes_binary_health_indicators_BRFSS2015.csv"      # bai chinh 86/14
F_3L = "diabetes_012_health_indicators_BRFSS2015.csv"        # nghiem phu 3-lop
RESAMPLES = ["none", "class_weight", "smote", "adasyn", "undersample"]

# ---- QUYET DINH NHOM: giu du 253.680 dong (khong dedup, khong doi nhan) + nguong F2 ----
BETA       = 2                                  # F2: recall nang gap 2 lan precision
# LUU Y: de cuong 4.5 ghi nguong toi da hoa F1; NHOM DA QUYET DINH dung F2 (bo sot ton hon canh bao nham
# khi sang loc). Day la DIEU CHINH CO CHU DICH so voi de cuong - phai neu trong bao cao. F1 van duoc bao cao (cot f1_class1).
THR_GRID   = np.linspace(0.01, 0.99, 199)       # 199 muc, buoc ~0,00495 (B va C dung chung)
THR_RULE   = "thr_val_maxF2"                    # ten quy tac nguong trong CSV
BASE_PREP  = dict(dedup=False, noise="keep")    # tien xu ly goc: du 253.680 dong

# ---- QUY TRINH 2 BUOC: DEV (khong cham TEST) -> nhom khoa -> TEST (chay 1 lan) ----
CODE_VERSION = "2026-12-08.1"
# >>> BEGIN EMBEDDED runlog (sinh tu dong boi tools/embed_runlog.py; KHONG sua tay) >>>
_RUNLOG_SRC = r'''"""Ghi log chạy: nhân đôi stdout ra file + cấu hình module logging + thu thập version môi trường.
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
'''
try:
    import runlog  # noqa: F401  (co code/runlog.py ben canh)
except ModuleNotFoundError:   # chay 1 file duy nhat (Kaggle/Colab): dung ban nhung san
    import sys as _sys
    import types as _types
    runlog = _types.ModuleType("runlog")
    exec(compile(_RUNLOG_SRC, "runlog(embedded)", "exec"), runlog.__dict__)
    _sys.modules["runlog"] = runlog
# <<< END EMBEDDED runlog <<<
from runlog import idx_digest
PHASE        = os.environ.get("B_PHASE", "dev").lower()    # "dev" (mac dinh) | "test"
LOCK_CFG     = OUT / "locked_config.json"                  # dev ghi, test doc
TEST_DONE    = OUT / "test_phase_done.json"                # test ghi -> chan chay lai
# Moi cau hinh dung de bao cao. "BEST" = chien luoc mat can bang duoc chon o dev.
# B0-B3 = mo hinh doi chung KHONG trong so (de cuong 4.4); A1 = ung vien + chien luoc da chon.
CONFIGS = [("B0_dummy", "dummy", "none"),
           ("B1_logistic", "logistic", "none"),
           ("B1b_decision_tree", "decision_tree", "none"),
           ("B2_random_forest", "random_forest", "none"),
           ("B3_xgboost", "primary", "none"),
           ("A1_xgboost", "primary", "BEST"),
           ("A1_stacking", "stacking", "BEST")]

# ---- XGBoost (CPU, tree_method="hist": tai lap duoc; khong dung GPU de ngưỡng khoa on dinh) ----
try:
    import xgboost as xgb
    XGB_OK = True
except Exception:
    xgb, XGB_OK = None, False
print(f"[deps] xgboost={xgb.__version__ if XGB_OK else 'THIEU'} (CPU, tree_method=hist)")

try:
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, confusion_matrix,
                                 f1_score, fbeta_score, matthews_corrcoef,
                                 precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.pipeline import Pipeline
    from sklearn.utils.class_weight import compute_sample_weight
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.neighbors import NearestNeighbors
except ImportError as e:
    raise SystemExit(f"[ERROR] thieu scikit-learn: {e}")

try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    IML_OK = True
except Exception:
    IML_OK = False
print(f"[deps] imbalanced-learn={'OK' if IML_OK else 'fallback numpy'}")

# ============================================================
#  PHAN 1 - TIM DU LIEU + TIM COT TARGET
# ============================================================
def find_csv(name):
    here = Path.cwd()
    roots = [here]
    for _ in range(4):
        here = here.parent
        roots.append(here)
    roots += [Path("/kaggle/input")]          # <- Them cho Kaggle
    for r in roots:
        d = r / "input"
        if d.exists():
            m = list(d.rglob(name))
            if m:
                return m[0]
    for c in (Path(name), Path("data") / name):
        if c.exists():
            return c
    return None

def file_digest(path, chunk=1 << 20):
    """Ma bam du lieu (de cuong 3.1): SHA-256 TOAN BO file + kich thuoc."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return {"sha256": h.hexdigest(), "size_bytes": int(path.stat().st_size)}

def find_target(df, prefer=None):
    low = {str(c).strip().lower(): c for c in df.columns}
    for cand in (prefer, "diabetes_binary", "diabetes_012", "diabetes"):
        if cand and cand in low:
            return low[cand]
    for c in df.columns:
        if "diab" in str(c).lower() and 1 < df[c].nunique(dropna=True) <= 5:
            print(f"  [WARN] dung cot fallback '{c}' - kiem tra!")
            return c
    raise SystemExit("[ERROR] khong tim thay cot target")

# ============================================================
#  PHAN 2 - TIEN XU LY
# ============================================================
def prepare(df, tcol, dedup=True, noise="majority"):
    stats = {"n_raw": len(df), "n_changed_by_noise": 0,
             "n_noisy_groups": 0, "n_collapsed_after_noise": 0}
    df = df.copy()
    if dedup:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
    stats["n_after_dedup"] = len(df)

    feats = [c for c in df.columns if c != tcol]
    if noise == "majority":
        grp = pd.util.hash_pandas_object(df[feats], index=False)
        nu = df.groupby(grp)[tcol].transform("nunique")
        noisy_mask = nu > 1
        if noisy_mask.any():
            noisy_grp = grp[noisy_mask]
            mode_map = (df.loc[noisy_mask].assign(_g=noisy_grp)
                       .groupby("_g")[tcol].agg(lambda s: s.mode().iloc[0]))
            new_vals = noisy_grp.map(mode_map)
            old = df.loc[noisy_mask, tcol].to_numpy()
            df.loc[noisy_mask, tcol] = new_vals.to_numpy()
            stats["n_changed_by_noise"] = int((old != new_vals.to_numpy()).sum())
            stats["n_noisy_groups"] = int(mode_map.size)
            if dedup:      # chi gop dong trung khi dedup=True; neu khong thi giu du dong
                n_before = len(df)
                df = df.drop_duplicates(keep="first").reset_index(drop=True)
                stats["n_collapsed_after_noise"] = n_before - len(df)
    stats["n_final"] = len(df)
    return df, feats, stats

def data_quality_stats(df, tcol, st_majority):
    """Thong ke trung lap / nhan xung dot tren du lieu GOC (de bao cao tai lap duoc).
    st_majority = stats tu prepare(..., dedup=False, noise="majority") cho 2 so:
    nhom xung dot va so dong bi doi nhan neu bo phieu da so (hoa -> nhan nho nhat)."""
    feats = [c for c in df.columns if c != tcol]
    grp = pd.util.hash_pandas_object(df[feats], index=False)   # 64-bit, va cham ~0
    n = len(df)
    n_unique = int(grp.nunique())
    conflict_rows = int((df.groupby(grp)[tcol].transform("nunique") > 1).sum())
    out = {"n_rows": n, "n_unique_vectors": n_unique,
           "n_extra_copies": n - n_unique,
           "pct_extra_copies": round(100 * (n - n_unique) / n, 2),
           "n_conflict_groups": int(st_majority["n_noisy_groups"]),
           "n_rows_in_conflict_groups": conflict_rows,
           "pct_rows_in_conflict_groups": round(100 * conflict_rows / n, 2),
           "n_rows_relabeled_if_majority": int(st_majority["n_changed_by_noise"]),
           "pct_rows_relabeled_if_majority": round(100 * st_majority["n_changed_by_noise"] / n, 2)}
    return out

# L3 (de cuong 4.4): danh sach cot DICH ly (nguyen goc khong so) -> resample
# KHONG duoc noi suy "may co" cac cot nay; chi lam tron ve muc hop le.
_DISCRETE_COLS: set = set()

_FEATURES_ORDER: list = []   # thu tu cot (ma dinh khi resample cot dich ly)

def encode(df, feats):
    global _DISCRETE_COLS, _FEATURES_ORDER
    X = df[feats].copy()
    _DISCRETE_COLS = set()
    for c in feats:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
            _DISCRETE_COLS.add(c)      # cot dich ly -> ket 0,1,... (khong noi suy)
        else:
            v = X[c].to_numpy(dtype=np.float64)
            if np.isfinite(v).all() and np.array_equal(v, np.round(v)):
                _DISCRETE_COLS.add(c)  # BRFSS ma hoa so nguyen (0/1, nhom tuoi, BMI...) -> lam tron sau SMOTE
    _FEATURES_ORDER = list(feats)
    return X.astype(np.float64)

def _discrete_indices():
    """Vi tri cot dich ly (ma hoa) trong thu muc feature cua encode gan nhat."""
    return [i for i, c in enumerate(_FEATURES_ORDER) if c in _DISCRETE_COLS]

def resample(X, y, strategy, seed=SEED):
    X = np.asarray(X); y = np.asarray(y)
    if strategy in ("none", "class_weight"):
        return X, y
    if IML_OK:
        s = {"smote": SMOTE(random_state=seed),
             "adasyn": ADASYN(random_state=seed),
             "undersample": RandomUnderSampler(random_state=seed)}[strategy]
        Xr, yr = s.fit_resample(X, y)
        # L3 (de cuong 4.4): sau SMOTE/ADASYN, lam tron cot dich ly (khong noi suy)
        if strategy in ("smote", "adasyn"):
            disc = _discrete_indices()
            if len(disc):
                Xr = Xr.copy()
                Xr[:, disc] = np.round(Xr[:, disc])
        return Xr, yr
    # ---- fallback thuan numpy ----
    rng = np.random.default_rng(seed)
    if strategy == "undersample":
        im, ma = np.where(y == 1)[0], np.where(y == 0)[0]
        if len(ma) <= len(im):
            return X, y
        keep = np.sort(rng.choice(ma, len(im), replace=False))
        idx = np.sort(np.concatenate([keep, im]))
        return X[idx], y[idx]
    Xm, Xa = X[y == 1], X[y == 0]
    extra = len(Xa) - len(Xm)
    if extra <= 0 or len(Xm) < 2:
        return X, y
    k = min(5, len(Xm) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(Xm)
    nn_idx = nn.kneighbors(Xm, return_distance=False)
    p = np.ones(len(Xm))
    if strategy == "adasyn":
        d = np.linalg.norm(Xm[nn_idx[:, 1:]] - Xm[:, None, :], axis=2).mean(axis=1)
        p = (1.0 / (d + 1e-6)) ** 2
    p /= p.sum()
    pick = rng.choice(len(Xm), size=extra, replace=True, p=p)
    which = nn_idx[pick, 1 + rng.integers(0, k, size=extra)]
    r = rng.random(extra)[:, None]
    gen = Xm[pick] + r * (Xm[which] - Xm[pick])
    # L3 (de cuong 4.4): cot dich ly (ma hoa 0/1/...) KHONG noi suy -> lam tron
    # ve muc hop le, tranh sinh ra gia tri "0.37" cho bien nhin nhac.
    disc = _discrete_indices()
    if len(disc):
        gen[:, disc] = np.round(gen[:, disc])
    return (np.vstack([X, gen]),
            np.concatenate([y, np.ones(extra, dtype=y.dtype)]))

# ============================================================
#  PHAN 4 - DANH GIA
# ============================================================
def metrics_at_threshold(y, prob, thr):
    yhat = (np.asarray(prob) >= thr).astype(int)
    out = {"AP": round(float(average_precision_score(y, prob)), 4),
           "accuracy": round(float(accuracy_score(y, yhat)), 4),
           "balanced_acc": round(float(balanced_accuracy_score(y, yhat)), 4),
           "f1_macro": round(float(f1_score(y, yhat, average="macro")), 4),
           "f1_class1": round(float(f1_score(y, yhat, pos_label=1, zero_division=0)), 4),
           "f2_class1": round(float(fbeta_score(y, yhat, beta=BETA, pos_label=1,
                                                zero_division=0)), 4),
           "precision_1": round(float(precision_score(y, yhat, pos_label=1, zero_division=0)), 4),
           "recall_1": round(float(recall_score(y, yhat, pos_label=1, zero_division=0)), 4),
           "specificity": round(float(recall_score(y, yhat, pos_label=0, zero_division=0)), 4),
           "mcc": round(float(matthews_corrcoef(y, yhat)), 4),
           "auc_roc": round(float(roc_auc_score(y, prob)), 4),
           "threshold": round(float(thr), 4)}
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out.update({"n_tp": int(tp), "n_fp": int(fp), "n_fn": int(fn), "n_tn": int(tn)})
    return out

def best_f2_threshold(y, prob):
    """Nguong toi uu F2 lop benh TREN VALIDATION (quyet dinh nhom).
    - Luoi THR_GRID: 199 muc tu 0,01 den 0,99 (np.linspace).
    - Quy tac xu ly hoa: so sanh BAT NGHIEM NGAT (>) khi duyet luoi tang dan
      -> khi F2 bang nhau thi lay nguong NHO nhat (nghiêng ve recall).
    - Dung rieng VAL; khong dung TEST.
    """
    best, best_f2 = 0.5, -1.0
    for t in THR_GRID:
        f2 = fbeta_score(y, (prob >= t).astype(int), beta=BETA, pos_label=1,
                         zero_division=0)
        if f2 > best_f2:
            best, best_f2 = float(t), float(f2)
    return best

def paired_bootstrap(y, prob_a, prob_b, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); n = len(y)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            deltas[b] = 0.0
            continue
        deltas[b] = (average_precision_score(yb, prob_a[idx])
                     - average_precision_score(yb, prob_b[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean()))
    return float(deltas.mean()), float(lo), float(hi), float(min(p, 1.0))

# ============================================================
#  PHAN 5 - MO HINH (A/C THAY HAM NAY)
#  Mo hinh chinh (B3/A1) = XGBoost (quyet dinh nhom). XGBoost khong co
#  class_weight="balanced" nen XGBBal dung trong so mau theo lop (tuong duong).
# ============================================================
class XGBBal(ClassifierMixin, BaseEstimator):
    """XGBoost + (tuy chon) class_weight='balanced' qua sample_weight; tuong thich sklearn
    (clone/StackingClassifier). CPU, tree_method='hist'."""
    def __init__(self, n_estimators=300, learning_rate=0.1, max_depth=6,
                 balanced=False, random_state=SEED, n_jobs=N_JOBS):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.balanced = balanced
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        sw = compute_sample_weight("balanced", y) if self.balanced else None
        self.model_ = xgb.XGBClassifier(
            n_estimators=int(self.n_estimators), learning_rate=float(self.learning_rate),
            max_depth=int(self.max_depth), tree_method="hist", importance_type="gain",
            random_state=self.random_state, n_jobs=self.n_jobs, verbosity=0)
        self.model_.fit(X, y, sample_weight=sw)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


# L1 (de cuong 4.3): tham so duoc CHON boi tune_hyperparams() (GridSearch 3-fold tren
# TRAIN, khong trong so). Neu chua duoc goi dung gia tri mac dinh duoi day (fallback).
# tune_hyperparams() ghi de cac gia tri nay khi chay thanh cong.
_BEST_PARAMS = {
    "primary": dict(n_estimators=300, learning_rate=0.1, max_depth=6),
    "random_forest": dict(n_estimators=300, max_depth=12),
}

def xgb_params(strategy):
    p = _BEST_PARAMS["primary"]
    return dict(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                max_depth=p["max_depth"], balanced=(strategy == "class_weight"),
                random_state=SEED, n_jobs=N_JOBS)

def build_model(model_id="primary", strategy="none"):
    cw = "balanced" if strategy == "class_weight" else None
    if model_id == "dummy":
        # B0 (de cuong 4.4): moc tham chieu cho mat can bang.
        # 'prior' -> luon doan lop da dong (accuracy = 86,1%, recall benh = 0)
        return DummyClassifier(strategy="prior")
    if model_id == "logistic":
        # De cuong 4.2.2: chuan hoa bien cho LogReg (mo hinh cay KHONG can)
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000,
                                                   class_weight=cw,
                                                   random_state=SEED))])
    if model_id == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=SEED)
    if model_id == "random_forest":
        p = _BEST_PARAMS["random_forest"]
        return RandomForestClassifier(n_estimators=p["n_estimators"],
                                      max_depth=p["max_depth"], class_weight=cw,
                                      random_state=SEED, n_jobs=N_JOBS)
    if model_id == "stacking":
        from sklearn.ensemble import StackingClassifier
        base = [("rf", RandomForestClassifier(n_estimators=200, random_state=SEED,
                                               n_jobs=N_JOBS, class_weight=cw))]
        if XGB_OK:
            base.append(("xgb", XGBBal(**xgb_params(strategy))))
        return StackingClassifier(estimators=base,
                                  final_estimator=LogisticRegression(max_iter=5000),
                                  cv=3)
    # ---- model chinh (default: primary) ----
    if XGB_OK:
        return XGBBal(**xgb_params(strategy))
    return RandomForestClassifier(n_estimators=300, class_weight=cw,
                                  random_state=SEED, n_jobs=N_JOBS)

# ============================================================
#  PHAN 5b - TIM SIEU THAM SO (L1, de cuong 4.3)
#  GridSearchCV 3-fold PHAN TANG tren TRAIN; ~12 cau hinh moi ho model;
#  chon theo average_precision (AP) - dong tieu chuan danh gia cua nhom (4.5).
#  KQ: mo hinh duoc fit la model DA CHON tham so (lock truoc khi test - 4.3).
# ============================================================
def tune_hyperparams(Xtr, ytr, strategy="none", n_folds=3, seed=SEED,
                     out_dir=None):
    """Tim sieu tham so cho 'primary' (XGBoost) + 'random_forest'.
    Chi chay tren TRAIN (CV trong fold), KHONG dung val/test.
    strategy="none" (quyet dinh nhom): tune KHONG trong so lop, de B1/B2/B3 va A1 dung chung tham so.
    Tra dict {model_id: best_params} va (neu out_dir) ghi hyperparams_search.csv."""
    results = {}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cw = "balanced" if strategy == "class_weight" else None

    if XGB_OK:
        base = dict(random_state=seed, n_jobs=N_JOBS, balanced=(strategy == "class_weight"))
        grid_xgb = {
            "n_estimators": [150, 300],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [4, 6],
        }
        # 2x3x2 = 12 cau hinh - trong nguon sac 10-15 (de cuong 4.3)
        rows = []
        for n_est in grid_xgb["n_estimators"]:
            for lr in grid_xgb["learning_rate"]:
                for md in grid_xgb["max_depth"]:
                    p = dict(base, n_estimators=n_est, learning_rate=lr, max_depth=md)
                    cv = []
                    for tr, va in skf.split(Xtr, ytr):
                        m2 = XGBBal(**p)
                        m2.fit(Xtr[tr], ytr[tr])
                        prob = m2.predict_proba(Xtr[va])[:, 1]
                        cv.append(average_precision_score(ytr[va], prob))
                    rows.append({**p, "cv_AP": round(float(np.mean(cv)), 4),
                                 "cv_AP_std": round(float(np.std(cv)), 4)})
        df = pd.DataFrame(rows)
        best = df.sort_values("cv_AP", ascending=False).iloc[0]
        results["primary"] = {"n_estimators": int(best["n_estimators"]),
                              "learning_rate": float(best["learning_rate"]),
                              "max_depth": int(best["max_depth"]),
                              "cv_AP": float(best["cv_AP"])}
        print(f"[tune] XGBoost best: {results['primary']} "
              f"({len(df)} cau hinh, 3-fold, theo AP)")

    p_rf = dict(n_estimators=300, max_depth=None, class_weight=cw,
                random_state=seed, n_jobs=N_JOBS)
    rf_rows = []
    for n_est in [200, 300]:
        for md in [None, 12, 20]:
            p = dict(p_rf, n_estimators=n_est, max_depth=md)
            cv = []
            for tr, va in skf.split(Xtr, ytr):
                m = RandomForestClassifier(**p)
                m.fit(Xtr[tr], ytr[tr])
                prob = m.predict_proba(Xtr[va])[:, 1]
                cv.append(average_precision_score(ytr[va], prob))
            rf_rows.append({"n_estimators": n_est, "max_depth": md,
                            "cv_AP": round(float(np.mean(cv)), 4)})
    rdf = pd.DataFrame(rf_rows)
    rb = rdf.sort_values("cv_AP", ascending=False).iloc[0]
    results["random_forest"] = {"n_estimators": int(rb["n_estimators"]),
                                "max_depth": None if pd.isna(rb["max_depth"]) else int(rb["max_depth"]),
                                "cv_AP": float(rb["cv_AP"])}
    print(f"[tune] RandomForest best: {results['random_forest']} (theo AP)")

    global _BEST_PARAMS
    _BEST_PARAMS["primary"] = {k: results["primary"][k] for k in
                               ("n_estimators", "learning_rate", "max_depth")}
    _BEST_PARAMS["random_forest"] = {"n_estimators": results["random_forest"]["n_estimators"],
                                     "max_depth": results["random_forest"]["max_depth"]}
    if out_dir is not None:
        pd.DataFrame.from_dict(results, orient="index").to_csv(
            out_dir / "hyperparams_search.csv")
    return results, df, rdf

# ============================================================
#  PHAN 6 - CV (3-fold stratified, resample TRONG fold)
# ============================================================
def cv_evaluate(X, y, strategy, model_id="primary", n_folds=N_FOLDS, seed=SEED):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aps, rec1, f1m, aucs = [], [], [], []
    for tr_i, va_i in skf.split(X, y):
        Xr, yr = resample(X[tr_i], y[tr_i], strategy, seed)
        m = build_model(model_id, strategy).fit(Xr, yr)
        p = m.predict_proba(X[va_i])[:, 1]
        yhat = (p >= 0.5).astype(int)
        aps.append(average_precision_score(y[va_i], p))
        rec1.append(recall_score(y[va_i], yhat, pos_label=1, zero_division=0))
        f1m.append(f1_score(y[va_i], yhat, average="macro"))
        aucs.append(roc_auc_score(y[va_i], p))
    return {"cv_AP": round(float(np.mean(aps)), 4), "cv_AP_std": round(float(np.std(aps)), 4),
            "cv_recall_1": round(float(np.mean(rec1)), 4),
            "cv_f1_macro": round(float(np.mean(f1m)), 4),
            "cv_auc": round(float(np.mean(aucs)), 4)}

def variant_transform(X, y, dedup, noise):
    """Ap dung bien the tien xu ly (dedup / bo phieu da so) len (X, y) cua PHAN TRAIN mot fold. Tra (X', y', stats)."""
    d = pd.DataFrame(np.asarray(X, dtype=float))
    d.columns = [f"f{j}" for j in range(d.shape[1])]
    d["_y"] = np.asarray(y).astype(int)
    dd, ff, st = prepare(d, "_y", dedup=dedup, noise=noise)
    return dd[ff].to_numpy(), dd["_y"].to_numpy(), st


def cv_evaluate_variant(X, y, dedup, noise, model_id="logistic", n_folds=N_FOLDS, seed=SEED):
    """ABLATION FOLD-LOCAL (Protocol V4): bien the chi ap dung len phan TRAIN cua tung fold; fold danh gia
    GIU NGUYEN du lieu va nhan goc. Cac bien the dung chung cung bo fold (StratifiedKFold tren y goc)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aps, rec1, f1m, aucs, used = [], [], [], [], []
    for tr_i, va_i in skf.split(X, y):
        Xt, yt, _ = variant_transform(X[tr_i], y[tr_i], dedup, noise)
        used.append(len(yt))
        m = build_model(model_id, "none").fit(Xt, yt)
        p = m.predict_proba(X[va_i])[:, 1]           # X[va_i], y[va_i]: du lieu + nhan GOC, khong bien doi
        yhat = (p >= 0.5).astype(int)
        aps.append(average_precision_score(y[va_i], p))
        rec1.append(recall_score(y[va_i], yhat, pos_label=1, zero_division=0))
        f1m.append(f1_score(y[va_i], yhat, average="macro"))
        aucs.append(roc_auc_score(y[va_i], p))
    return {"cv_AP": round(float(np.mean(aps)), 4), "cv_AP_std": round(float(np.std(aps)), 4),
            "cv_recall_1": round(float(np.mean(rec1)), 4), "cv_f1_macro": round(float(np.mean(f1m)), 4),
            "cv_auc": round(float(np.mean(aucs)), 4), "n_train_used_mean": round(float(np.mean(used)), 1)}


def check_3class_alignment(df_bin, tcol, df3, t3):
    """File 3 lop dung duoc chi khi (1) cung so dong, (2) 21 cot dac trung cung TEN, THU TU va GIA TRI tung dong,
    (3) Diabetes_012 == 2 <=> Diabetes_binary == 1 (S9 Label Audit: nhi phan chi la lop 2, tien DTD -> 0).
    Tra (ok, ly_do_that_bai, crosstab 3-lop x nhi phan)."""
    why = []
    feats = [c for c in df_bin.columns if c != tcol]
    feats3 = [c for c in df3.columns if c != t3]
    if len(df3) != len(df_bin):
        why.append(f"so dong khac nhau ({len(df3)} vs {len(df_bin)})")
    if feats3 != feats:
        why.append("21 cot dac trung khac ten/thu tu")
    if not why and not np.array_equal(df3[feats].to_numpy(), df_bin[feats].to_numpy()):
        why.append("gia tri dac trung khong thang hang tung dong")
    ct = None
    if not why:
        y3, yb = df3[t3].to_numpy().astype(int), df_bin[tcol].to_numpy().astype(int)
        ct = pd.crosstab(y3, yb).reindex(index=[0, 1, 2], columns=[0, 1], fill_value=0)
        if not np.array_equal((y3 == 2).astype(int), yb):
            why.append("nhan khong thoa Diabetes_012 == 2 <=> Diabetes_binary == 1")
    return (not why), why, ct


# ============================================================
#  PHAN 7 - CHAY 2 BUOC: DEV (khong cham TEST) -> nhom KHOA -> TEST (1 lan)
#    B_PHASE=dev  (mac dinh): tune, ablation, ma tran, chon chien luoc, kiem tra nhom
#                 vector trung (chi TRAIN), nguong F2 tren VAL -> locked_config.json
#    B_PHASE=test           : doc locked_config.json, danh gia TEST DUNG MOT LAN
#                 (ghi test_phase_done.json; chay lai can B_ALLOW_RETEST=1)
# ============================================================
def _config_list(best_strategy):
    return [(cid, mid, best_strategy if st == "BEST" else st) for cid, mid, st in CONFIGS]


def _load_base():
    """Doc CSV goc + tien xu ly goc (du dong) -> X, y (dung chung cho dev va test)."""
    path = find_csv(F_2L)
    if path is None:
        raise SystemExit(f"[ERROR] khong tim thay {F_2L}. "
                         "Add Input dataset 'diabetes-health-indicators-dataset'.")
    print(f"[OK] Du lieu: {path}")
    dig = file_digest(path)
    print(f"[data] ma bam: sha256={dig['sha256'][:16]}... | "
          f"size={dig['size_bytes']:,} bytes")
    df_raw = pd.read_csv(path)
    tcol = find_target(df_raw)
    vc = df_raw[tcol].value_counts(normalize=True).round(4).to_dict()
    print(f"[data] shape={df_raw.shape} | target='{tcol}' | phan bo: {vc}")
    return df_raw, tcol, dig


def _split(y_all):
    tr_i, tmp_i = train_test_split(np.arange(len(y_all)), test_size=0.30,
                                   stratify=y_all, random_state=SEED)
    va_i, te_i = train_test_split(tmp_i, test_size=0.50, stratify=y_all[tmp_i],
                                  random_state=SEED)
    return tr_i, va_i, te_i


def _fit_config(Xtr, ytr, mid, strat):
    Xr, yr = resample(Xtr, ytr, strat, SEED)
    return build_model(mid, strat).fit(Xr, yr), int(len(yr))


# ---------------------------------------------------------------- DEV
def main_dev():
    t0 = time.time()
    print(f"[version] {CODE_VERSION} | PHASE=dev: KHONG dung TEST")
    df_raw, tcol, dig = _load_base()

    # ---- 7.1 chu bien so sanh (doi DUNG 1 yeu to) ----
    variants = {"raw (khong dedup, giu nhan)":  dict(dedup=False, noise="keep"),
                "dedup (giu nhan)":             dict(dedup=True,  noise="keep"),
                "noise-majority (khong dedup)": dict(dedup=False, noise="majority")}
    prepared = {}
    for name, kw in variants.items():
        dd, ff, st = prepare(df_raw, tcol, **kw)
        prepared[name] = (dd, ff, st)
        print(f"[prep] {name:22s} raw={st['n_raw']:,} -> final={st['n_final']:,} "
              f"| doi {st['n_changed_by_noise']:,} nhan/{st['n_noisy_groups']:,} nhom "
              f"| gop {st['n_collapsed_after_noise']:,}")
    BASE = "raw (khong dedup, giu nhan)"
    dq = data_quality_stats(df_raw, tcol, prepared["noise-majority (khong dedup)"][2])
    pd.DataFrame([dq]).to_csv(OUT / "data_quality_stats.csv", index=False)
    print(f"[data] {dq['n_rows']:,} dong / {dq['n_unique_vectors']:,} vector khac nhau "
          f"| ban sao {dq['n_extra_copies']:,} ({dq['pct_extra_copies']}%) "
          f"| {dq['n_conflict_groups']:,} nhom nhan xung dot = "
          f"{dq['n_rows_in_conflict_groups']:,} dong ({dq['pct_rows_in_conflict_groups']}%) "
          f"| bo phieu da so doi {dq['n_rows_relabeled_if_majority']:,} nhan "
          f"({dq['pct_rows_relabeled_if_majority']}%)")
    d, feats, st = prepared[BASE]
    X_all = encode(d, feats).to_numpy()
    y_all = d[tcol].to_numpy()

    # ---- 7.2 split stratified 70/15/15 seed 42 (chi luu chi so, KHONG tai X/y test) ----
    tr_i, va_i, te_i = _split(y_all)
    Xtr, ytr = X_all[tr_i], y_all[tr_i]
    Xva, yva = X_all[va_i], y_all[va_i]
    print(f"[split] train={len(tr_i):,} | val={len(va_i):,} | test={len(te_i):,} (seed={SEED})")
    print(f"[split] ty le lop benh (train/val/test): "
          f"{ytr.mean():.4f} / {yva.mean():.4f} / {y_all[te_i].mean():.4f}")
    from runlog import check_canonical
    check_canonical(dig["sha256"], idx_digest(tr_i, va_i, te_i), tr_i, va_i, te_i)
    np.save(OUT / "idx_train.npy", tr_i)
    np.save(OUT / "idx_val.npy", va_i)
    np.save(OUT / "idx_test.npy", te_i)
    pd.DataFrame({"feature": feats, "index_order": range(len(feats))}).to_csv(
        OUT / "feature_order.csv", index=False)

    # ---- 7.2b TIM SIEU THAM SO: 3-fold CV tren TRAIN, KHONG trong so lop (quyet dinh nhom) ----
    print("\n" + "=" * 72 + "\n7.2b TIM SIEU THAM SO (3-fold CV tren TRAIN, theo AP, khong trong so)\n" + "=" * 72)
    t_tune = time.time()
    try:
        tune_hyperparams(Xtr, ytr, strategy="none", n_folds=3, seed=SEED, out_dir=OUT)
        print(f"[tune] xong sau {time.time()-t_tune:.0f}s -> tham so da lock vao build_model()")
    except Exception as e:
        print(f"[tune] BO QUA (giu tham so mac dinh): {e}")

    # ---- 7.3 ABLATION tien xu ly (CV tren train) ----
    print("\n" + "=" * 72 + "\nABLATION - YEU TO TIEN XU LY (CV tren TRAIN)\n" + "=" * 72)
    rows = []
    feats_raw = [c for c in df_raw.columns if c != tcol]
    Xtr_abl = encode(df_raw.iloc[tr_i].reset_index(drop=True), feats_raw).to_numpy()   # CHI TRAIN chinh, du lieu goc
    ytr_abl = df_raw[tcol].to_numpy()[tr_i].astype(int)
    for name, kw in variants.items():
        row = {"factor": "preprocessing", "setting": name,
               "scope": "fold-local: bien the chi ap dung len phan TRAIN cua tung fold; fold danh gia giu du lieu + nhan goc"}
        row.update(cv_evaluate_variant(Xtr_abl, ytr_abl, kw["dedup"], kw["noise"], "logistic"))
        row["n_final"] = row.pop("n_train_used_mean")
        rows.append(row)
    prep_df = pd.DataFrame(rows)
    ref = prep_df[prep_df["setting"] == BASE].iloc[0]["cv_AP"]
    prep_df["delta_AP"] = (prep_df["cv_AP"] - ref).round(4)
    prep_df.to_csv(OUT / "ablation_preprocessing.csv", index=False)
    print(prep_df[["setting", "n_final", "cv_AP", "delta_AP",
                   "cv_recall_1", "cv_f1_macro"]].to_string(index=False))

    # ---- 7.4 MA TRAN model x resample (CV tren TRAIN) -> chon chien luoc ----
    print("\n" + "=" * 72 + "\nMA TRAN: 6 model x 5 resample (CV tren TRAIN)\n" + "=" * 72)
    models = ["dummy", "logistic", "decision_tree", "random_forest", "primary", "stacking"]
    grid_rows = []
    for mid in models:
        strat_list = ["none"] if mid == "dummy" else RESAMPLES
        for strat in strat_list:
            t_s = time.time()
            r = {"model": mid, "strategy": strat}
            r.update(cv_evaluate(Xtr, ytr, strat, mid))
            r["sec"] = round(time.time() - t_s, 1)
            grid_rows.append(r)
            print(f"  [cv] {mid:14s} x {strat:12s} AP={r['cv_AP']:.4f} "
                  f"R1={r['cv_recall_1']:.3f} F1m={r['cv_f1_macro']:.3f} ({r['sec']}s)")
    grid = pd.DataFrame(grid_rows)
    prim = grid[grid["model"] == "primary"]
    cap = prim["cv_f1_macro"].max() - 0.01
    cand = prim[prim["cv_f1_macro"] >= cap].sort_values(["cv_AP", "cv_recall_1"],
                                                        ascending=False)
    best_strategy = cand.iloc[0]["strategy"]
    print(f"\n[CHON] strategy = '{best_strategy}' (CV AP={cand.iloc[0]['cv_AP']}, "
          f"recall_1={cand.iloc[0]['cv_recall_1']}) - trong nhom F1macro gan toi da")
    grid.to_csv(OUT / "grid_model_x_resample.csv", index=False)
    pd.DataFrame([{"chosen_strategy": best_strategy,
                   "rule": "AP cao nhat trong nhom F1macro >= max-0.01, tie-break recall_1",
                   "cv_AP": float(cand.iloc[0]["cv_AP"]),
                   "cv_recall_1": float(cand.iloc[0]["cv_recall_1"]),
                   "seed": SEED, "n_folds": N_FOLDS}]).to_csv(
        OUT / "chosen_strategy.csv", index=False)

    # ---- 7.5 NGHIEM PHU: 3-lop (CV) ----
    print("\n" + "=" * 72 + "\nNGHIEM PHU: 3-lop (lop thieu ~1,8%)\n" + "=" * 72)
    p3 = find_csv(F_3L)
    if p3 is not None:
        df3 = pd.read_csv(p3)
        t3 = find_target(df3, prefer="diabetes_012")
        aligned, why3, ct3 = check_3class_alignment(df_raw, tcol, df3, t3)
        import json as _json
        (OUT / "aux_3class_alignment.json").write_text(_json.dumps({
            "aligned": bool(aligned), "reasons_if_not": why3,
            "rule": "21 cot dac trung giong het ten/thu tu/gia tri tung dong VA (Diabetes_012 == 2) <=> (Diabetes_binary == 1)",
            "crosstab_3class_x_binary": (None if ct3 is None else
                {f"3class={i}": {f"binary={j}": int(ct3.loc[i, j]) for j in (0, 1)} for i in (0, 1, 2)})},
            indent=2, ensure_ascii=False), encoding="utf-8")
        if not aligned:
            print("[3-lop] BO QUA: file 3 lop khong thoa dieu kien thang hang (" + "; ".join(why3) + ") "
                  "-> khong the gioi han trong TRAIN chinh (tranh dung val/test).")
            df3 = None
        else:
            df3 = df3.iloc[tr_i].reset_index(drop=True)   # chi TRAIN chinh
            print(f"[3-lop] thang hang voi file nhi phan -> chi dung TRAIN chinh ({len(df3):,} dong)")
    if p3 is not None and df3 is not None:
        d3, f3, s3 = prepare(df3, t3, **BASE_PREP)
        X3 = encode(d3, f3).to_numpy(); y3 = d3[t3].to_numpy()
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        rows3 = []
        for strat in ("none", "class_weight"):
            ap3, f1m3 = [], []
            for a, b in skf.split(X3, y3):
                Xr, yr = resample(X3[a], y3[a], strat, SEED)
                m = build_model("primary", strat).fit(Xr, yr)
                p3_ = m.predict_proba(X3[b])[:, 2]
                ap3.append(average_precision_score((y3[b] == 2).astype(int), p3_))
                f1m3.append(f1_score(y3[b], m.predict(X3[b]), average="macro"))
            row3 = {"strategy": strat, "AP_class2": round(float(np.mean(ap3)), 4),
                    "AP_class2_std": round(float(np.std(ap3)), 4),
                    "F1_macro": round(float(np.mean(f1m3)), 4), "n_rows": int(len(y3)), "scope": "train-only",
                    "note": "SMOTE/ADASYN khong dung: lop 1 (tien duong) chi ~1,8%"}
            rows3.append(row3)
            print(f"[3-lop] strategy={strat:12s} AP(cua lop 2)={row3['AP_class2']:.4f} "
                  f"| F1macro={row3['F1_macro']:.4f}")
        pd.DataFrame(rows3).to_csv(OUT / "aux_3class_results.csv", index=False)
    elif p3 is None:
        print("[3-lop] file khong ton tai - bo qua")

    # ---- 7.6 KIEM TRA DO NHAY: chia theo nhom vector trung (de cuong 4.1) ----
    # Chi dung TRAIN (khong cham val/test). Nhom = cac dong cung vector dac trung.
    # KHONG goi la "chia theo benh nhan": file khong co ma dinh danh.
    print("\n" + "=" * 72 + "\nDO NHAY VOI TRUNG LAP: GroupKFold theo nhom vector (chi TRAIN)\n" + "=" * 72)
    try:
        grp_all = pd.util.hash_pandas_object(d[feats], index=False).to_numpy()
        grp_tr = grp_all[tr_i]
        n_groups = int(len(np.unique(grp_tr)))
        sizes = pd.Series(grp_tr).value_counts()
        print(f"[nhom] TRAIN {len(tr_i):,} dong / {n_groups:,} nhom vector "
              f"| nhom lon nhat = {int(sizes.iloc[0]):,} dong")
        codes = pd.factorize(grp_tr)[0]
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=N_FOLDS)
        aps_g = []
        for a, b in gkf.split(Xtr, ytr, groups=codes):
            mg, _ = _fit_config(Xtr[a], ytr[a], "primary", best_strategy)
            aps_g.append(average_precision_score(ytr[b], mg.predict_proba(Xtr[b])[:, 1]))
        skf_c = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        aps_s = []
        for a, b in skf_c.split(Xtr, ytr):
            ms, _ = _fit_config(Xtr[a], ytr[a], "primary", best_strategy)
            aps_s.append(average_precision_score(ytr[b], ms.predict_proba(Xtr[b])[:, 1]))
        row_g = {"split_type": "group_split (theo nhom vector trung)",
                 "cv_AP": round(float(np.mean(aps_g)), 4), "cv_AP_std": round(float(np.std(aps_g)), 4),
                 "n_groups": n_groups,
                 "note": f"de cuong 4.1; chi TRAIN; XGBoost + {best_strategy}"}
        row_s = {"split_type": "stratified (mac dinh)",
                 "cv_AP": round(float(np.mean(aps_s)), 4), "cv_AP_std": round(float(np.std(aps_s)), 4),
                 "n_groups": n_groups, "note": "baseline so sanh cung model + strategy, chi TRAIN"}
        pd.DataFrame([row_s, row_g]).to_csv(OUT / "group_split_sensitivity.csv", index=False)
        print(f"[nhom] AP stratified  = {row_s['cv_AP']:.4f} (sd {row_s['cv_AP_std']:.4f})")
        print(f"[nhom] AP group split = {row_g['cv_AP']:.4f} (sd {row_g['cv_AP_std']:.4f})")
        print(f"[nhom] chenh lech     = {row_g['cv_AP'] - row_s['cv_AP']:+.4f} -> ket qua "
              f"{'KHONG nhay' if abs(row_g['cv_AP'] - row_s['cv_AP']) < 0.01 else 'NHAY voi trung lap'}")
    except Exception as e:
        print(f"[nhom] bo qua: {e}")

    # ---- 7.7 BUOC VAL: fit TRAIN -> nguong F2 tren VAL (khong dung TEST) ----
    print("\n" + "=" * 72 + "\nVAL: fit TRAIN -> chon nguong F2 tren VAL (chua cham TEST)\n" + "=" * 72)
    val_rows, thr_lock = [], {}
    for cid, mid, strat in _config_list(best_strategy):
        m, n_res = _fit_config(Xtr, ytr, mid, strat)
        p_va = m.predict_proba(Xva)[:, 1]
        thr = best_f2_threshold(yva, p_va)
        thr_lock[cid] = float(thr)
        for name, t in (("thr_0.5", 0.5), (THR_RULE, thr)):
            met = metrics_at_threshold(yva, p_va, t)
            met.update({"config": cid, "model": mid, "strategy": strat,
                        "threshold_rule": name, "n_train_resampled": n_res,
                        "seed": SEED, "n_folds": N_FOLDS})
            val_rows.append(met)
            print(f"[val] {cid:18s} {name:14s} AP={met['AP']:.4f} R1={met['recall_1']:.3f} "
                  f"P1={met['precision_1']:.3f} F2={met['f2_class1']:.3f} AUC={met['auc_roc']:.3f}")
    pd.DataFrame(val_rows).to_csv(OUT / "val_metrics.csv", index=False)

    lock = {"code_version": CODE_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": runlog.collect_env_versions(),
            "seed": SEED, "n_folds": N_FOLDS, "beta": BETA,
            "thr_grid": {"start": 0.01, "stop": 0.99, "n": 199, "tie_break": "nguong nho hon"},
            "tuned_under_strategy": "none",
            "best_strategy": str(best_strategy),
            "hyperparams": {k: {a: (None if b is None else (int(b) if isinstance(b, (int, np.integer)) else float(b)))
                                for a, b in v.items()} for k, v in _BEST_PARAMS.items()},
            "configs": [[c, m, s] for c, m, s in _config_list(best_strategy)],
            "thresholds_val_maxF2": thr_lock,
            "data": {"n_rows": int(len(y_all)), "n_train": int(len(tr_i)),
                     "n_val": int(len(va_i)), "n_test": int(len(te_i)),
                     "sha256": dig["sha256"], "size_bytes": int(dig["size_bytes"]),
                     "idx_sha256": idx_digest(tr_i, va_i, te_i)}}
    LOCK_CFG.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[LOCK] da ghi {LOCK_CFG}")
    print("=" * 72)
    print(f"[OK] DEV XONG sau {time.time()-t0:.0f}s. TEST CHUA DUOC CHAM.")
    print("     Buoc tiep: nhom xem val_metrics.csv + locked_config.json; khi KHOA ->")
    print("     dat B_PHASE=test va chay lai (chi chay MOT LAN).")
    print("=" * 72)


# ---------------------------------------------------------------- TEST
def main_test():
    t0 = time.time()
    print(f"[version] {CODE_VERSION} | PHASE=test: danh gia TEST theo cau hinh da khoa")
    if not LOCK_CFG.exists():
        raise SystemExit(f"[ERROR] chua co {LOCK_CFG}. Chay B_PHASE=dev truoc va de nhom khoa.")
    if TEST_DONE.exists() and os.environ.get("B_ALLOW_RETEST") != "1":
        raise SystemExit(f"[ERROR] TEST da duoc chay ({TEST_DONE.read_text(encoding='utf-8')[:120]}...). "
                         "Chay lai TEST can ly do ro rang va dat B_ALLOW_RETEST=1.")
    lock = json.loads(LOCK_CFG.read_text(encoding="utf-8"))
    if lock["code_version"] != CODE_VERSION:
        print(f"[WARN] code_version khac: lock={lock['code_version']} vs code={CODE_VERSION}")
    best_strategy = lock["best_strategy"]
    for k, v in lock["hyperparams"].items():          # khoi phuc tham so da khoa (khong tune lai)
        _BEST_PARAMS[k] = v
    print(f"[LOCK] strategy={best_strategy} | hyperparams={_BEST_PARAMS}")

    df_raw, tcol, dig = _load_base()
    if "sha256" not in lock["data"]:
        raise SystemExit("[ERROR] locked_config.json cu (ma bam 1 MB dau). "
                         "Chay lai B_PHASE=dev voi code moi roi khoa lai.")
    if dig["sha256"] != lock["data"]["sha256"]:
        raise SystemExit("[ERROR] ma bam du lieu khac voi luc khoa -> khong the danh gia TEST.")
    d, feats, st = prepare(df_raw, tcol, **BASE_PREP)
    X_all = encode(d, feats).to_numpy(); y_all = d[tcol].to_numpy()
    tr_i, va_i, te_i = (np.load(OUT / f"idx_{k}.npy") for k in ("train", "val", "test"))
    r_tr, r_va, r_te = _split(y_all)
    if not (np.array_equal(tr_i, r_tr) and np.array_equal(va_i, r_va) and np.array_equal(te_i, r_te)):
        raise SystemExit("[ERROR] idx_*.npy khong khop split tai lap -> dung lai.")
    if lock["data"].get("idx_sha256") != idx_digest(tr_i, va_i, te_i):
        raise SystemExit("[ERROR] ma bam idx_*.npy khac luc khoa -> khong the danh gia TEST.")
    Xtr, ytr = X_all[tr_i], y_all[tr_i]
    Xva, yva = X_all[va_i], y_all[va_i]
    Xte, yte = X_all[te_i], y_all[te_i]
    print(f"[split] train={len(ytr):,} | val={len(yva):,} | test={len(yte):,}")

    print("\n" + "=" * 72 + "\nTEST (MOT LAN): fit TRAIN -> nguong da KHOA -> TEST\n" + "=" * 72)
    final_rows, proba = [], {}
    for cid, mid, strat in _config_list(best_strategy):
        m, n_res = _fit_config(Xtr, ytr, mid, strat)
        thr = float(lock["thresholds_val_maxF2"][cid])
        thr_re = best_f2_threshold(yva, m.predict_proba(Xva)[:, 1])   # kiem tra tai lap
        if abs(thr_re - thr) > 1e-9:
            print(f"[WARN] {cid}: nguong tai lap {thr_re:.4f} != nguong khoa {thr:.4f} "
                  "(dung nguong KHOA)")
        p_te = m.predict_proba(Xte)[:, 1]
        proba[cid] = p_te
        for name, t in (("thr_0.5", 0.5), (THR_RULE, thr)):
            met = metrics_at_threshold(yte, p_te, t)
            met.update({"config": cid, "model": mid, "strategy": strat,
                        "threshold_rule": name, "n_train_resampled": n_res,
                        "seed": SEED, "n_folds": N_FOLDS})
            final_rows.append(met)
            print(f"[test] {cid:18s} {name:14s} AP={met['AP']:.4f} R1={met['recall_1']:.3f} "
                  f"P1={met['precision_1']:.3f} F2={met['f2_class1']:.3f} "
                  f"F1m={met['f1_macro']:.3f} AUC={met['auc_roc']:.3f} MCC={met['mcc']:.3f}")
    pd.DataFrame(final_rows).to_csv(OUT / "final_test_metrics.csv", index=False)
    np.savez_compressed(OUT / "test_predictions.npz", y_test=yte,
                        **{f"proba_{cid}": p for cid, p in proba.items()})

    # ---- BOOTSTRAP: A1 vs cac baseline khong trong so + chinh no khong trong so ----
    if not FAST:
        print("\n" + "=" * 72 + f"\nPAIRED BOOTSTRAP ({N_BOOT} lan) tren TEST\n" + "=" * 72)
        pairs = [("A1_vs_B1_logistic", "A1_xgboost", "B1_logistic"),
                 ("A1_vs_B2_rf", "A1_xgboost", "B2_random_forest"),
                 ("A1_vs_B3_xgboost", "A1_xgboost", "B3_xgboost"),
                 ("A1_vs_A1_stacking", "A1_xgboost", "A1_stacking"),
                 ("A1_vs_B0_dummy", "A1_xgboost", "B0_dummy")]
        boot_rows = []
        for name, a, b in pairs:
            dlt, lo, hi, p = paired_bootstrap(yte, proba[a], proba[b])
            sig = "DANG KE" if (lo > 0 or hi < 0) else "KHONG DU BA CHUNG"
            boot_rows.append({"comparison": name, "delta_AP": round(dlt, 4),
                              "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                              "p_value": round(p, 4), "significant": sig})
            print(f"[boot] {name:22s} dAP={dlt:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] "
                  f"p={'<0.001' if p < 0.001 else f'{p:.3f}'} -> {sig}")
        pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_ci.csv", index=False)

    # ---- PHAN TICH NHOM TUOI / GIOI (de cuong 4.6): mo hinh A1, nguong da khoa ----
    print("\n" + "=" * 72 + "\nPHAN TICH THEO NHOM TUOI / GIOI (de cuong 4.6)\n" + "=" * 72)
    try:
        sub_rows = []
        d_sub = d.reset_index(drop=True)
        col_age = next((c for c in d_sub.columns if c.lower() == "age"), None)
        col_sex = next((c for c in d_sub.columns if c.lower() == "sex"), None)
        if col_age and col_sex:
            age_v = d_sub.loc[te_i, col_age].to_numpy()
            sex_v = d_sub.loc[te_i, col_sex].to_numpy()
            p_a1 = proba["A1_xgboost"]
            thr_used = float(lock["thresholds_val_maxF2"]["A1_xgboost"])
            yhat_sub = (p_a1 >= thr_used).astype(int)
            for gname, gvals in (("Age", age_v), ("Sex", sex_v)):
                for gv in sorted(pd.unique(gvals)):
                    mask = gvals == gv
                    if mask.sum() < 30:
                        continue
                    ys, ps, hs = yte[mask], p_a1[mask], yhat_sub[mask]
                    if len(np.unique(ys)) < 2:
                        continue
                    sub_rows.append({
                        "group_type": gname, "group_value": int(gv),
                        "n_test": int(mask.sum()), "n_positive": int(ys.sum()),
                        "pos_rate": round(float(ys.mean()), 4),
                        "AP": round(float(average_precision_score(ys, ps)), 4),
                        "recall_1": round(float(recall_score(ys, hs, pos_label=1, zero_division=0)), 4),
                        "precision_1": round(float(precision_score(ys, hs, pos_label=1, zero_division=0)), 4),
                        "threshold": thr_used})
            if sub_rows:
                sub_df = pd.DataFrame(sub_rows)
                sub_df.to_csv(OUT / "subgroup_age_sex.csv", index=False)
                print(sub_df.to_string(index=False))
    except Exception as e:
        print(f"[subgroup] bo qua: {e}")

    TEST_DONE.write_text(json.dumps({
        "code_version": CODE_VERSION, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lock_file": str(LOCK_CFG), "n_test": int(len(yte)),
        "note": "TEST da chay. Chay lai can B_ALLOW_RETEST=1 va phai ghi ly do vao bao cao."},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"[OK] TEST XONG sau {time.time()-t0:.0f}s -> {OUT}/ (da ghi {TEST_DONE.name})")
    print("=" * 72)


def main():
    from runlog import setup_run_log, block_test_phase
    block_test_phase(PHASE)
    setup_run_log(OUT, PHASE, {"code_version": CODE_VERSION, "phase": PHASE, "seed": SEED,
                               "n_folds": N_FOLDS, "n_boot": N_BOOT, "fast": FAST,
                               "beta(F2)": BETA, "n_jobs": N_JOBS})
    if PHASE == "dev":
        main_dev()
    elif PHASE == "test":
        main_test()
    else:
        raise SystemExit(f"[ERROR] B_PHASE='{PHASE}' khong hop le (dung 'dev' hoac 'test').")


if __name__ == "__main__":
    main()
