import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- CONFIG
SEED      = 42
N_FOLDS   = 3
N_BOOT    = 1000
N_JOBS    = 2        # Kaggle chi co 2 CPU -> khong dung n_jobs=-1
FAST      = os.environ.get("B_FAST", "0") == "1"   # B_FAST=1: bo bootstrap (smoke test)
K_GRID    = [21, 15, 10, 5]       # de cuong 2.2: so sanh 21 voi 15, 10, 5 bien
DELTA_TOL = 0.01                  # de cuong 2.2: AP giam khong qua 0.01 tuyet doi
STRATEGY  = "class_weight"          # strategy da chon o B2/B3
# ---- QUYET DINH NHOM (phai TRUNG B2/B3): du 253.680 dong + nguong F2 ----
BETA      = 2
THR_RULE  = "thr_val_maxF2"
BASE_PREP = dict(dedup=False, noise="keep")
# ---- QUY TRINH 2 BUOC (giong B2/B3): DEV (khong cham TEST) -> nhom khoa -> TEST (1 lan) ----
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
PHASE        = os.environ.get("B_PHASE", "dev").lower()   # "dev" (mac dinh) | "test"
RESULTS   = Path("report/results/B4")
LOCK_B4      = RESULTS / "b4_locked_config.json"
TEST_DONE_B4 = RESULTS / "b4_test_phase_done.json"
FIGURES   = Path("report/figures/B4")
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

F_2L = "diabetes_binary_health_indicators_BRFSS2015.csv"

try:
    # (LogisticRegression khong dung trong B4)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import (f_classif, mutual_info_classif,
                                           VarianceThreshold)
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, confusion_matrix,
                                 f1_score, fbeta_score, matthews_corrcoef,
                                 precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.model_selection import StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight
    print("[deps] scikit-learn OK")
except ImportError as e:
    raise SystemExit(f"[ERROR] thieu scikit-learn: {e}")

try:
    import xgboost as xgb
    XGB_OK = True
    print(f"[deps] xgboost {xgb.__version__} OK (CPU, tree_method=hist)")
except Exception:
    xgb, XGB_OK = None, False
    print("[deps] xgboost chua co -> dung RandomForest (cai: !pip install xgboost)")

# ----------------------------------------------------------------
# L1 (de cuong 4.3): B4 PHAI dung chung tham so da tune o B2/B3 de
# "AP/AUC trung B2/B3" van dung -> doc hyperparams_search.csv cua B2/B3,
# neu chua co thi dung gia tri mac dinh (fallback an toan).
# ----------------------------------------------------------------
def _load_tuned_params():
    p = Path("report/results/B2_B3/hyperparams_search.csv")
    if p.exists():
        try:
            df = pd.read_csv(p, index_col=0)
            lp, rp = df.loc["primary"], df.loc["random_forest"]
            print(f"[tune] dung lai tham so B2/B3: "
                  f"XGB(n_est={int(lp['n_estimators'])}, lr={lp['learning_rate']}, "
                  f"max_depth={int(lp['max_depth'])}); "
                  f"RF(n_est={int(rp['n_estimators'])}, "
                  f"max_depth={'None' if pd.isna(rp.get('max_depth', np.nan)) else int(rp['max_depth'])})")
            return lp, rp
        except Exception as e:
            print(f"[tune] khong doc duoc {p.name} ({e}). File nay co the ghi bang ban loi "
                  f"cu: chay lai b2_b3_pipeline.py de tao lai -> tam dung gia tri mac dinh")
    else:
        print("[tune] chua co hyperparams_search.csv (B2/B3 chua chay) -> gia tri mac dinh")
    return None, None

_TUNED_XGB, _TUNED_RF = _load_tuned_params()

# Uu tien locked_config.json cua B2/B3 (chien luoc + sieu tham so da khoa); neu chua co
# thi dung hyperparams_search.csv / mac dinh o tren.
_B23_LOCK_P = Path("report/results/B2_B3/locked_config.json")
if _B23_LOCK_P.exists():
    _b23 = json.loads(_B23_LOCK_P.read_text(encoding="utf-8"))
    STRATEGY = _b23["best_strategy"]
    _TUNED_XGB = _b23["hyperparams"]["primary"]
    _TUNED_RF = _b23["hyperparams"]["random_forest"]
    print(f"[lock] dung locked_config.json cua B2/B3: strategy={STRATEGY} | XGB={_TUNED_XGB}")
else:
    print("[lock] chua co locked_config.json cua B2/B3 -> strategy/tham so mac dinh (chay B2/B3 dev truoc)")

# =========================================================================
#  PHAN 1 - TIM DU LIEU (tu dong)
# =========================================================================
def find_csv(name=F_2L):
    here = Path.cwd()
    roots = [here]
    for _ in range(4):
        here = here.parent
        roots.append(here)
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

def find_target(df):
    low = {str(c).strip().lower(): c for c in df.columns}
    for cand in ("diabetes_binary", "diabetes_012", "diabetes"):
        if cand in low:
            return low[cand]
    for c in df.columns:
        if "diab" in str(c).lower() and 1 < df[c].nunique(dropna=True) <= 5:
            print(f"  [WARN] dung cot fallback '{c}' - kiem tra!")
            return c
    raise SystemExit("[ERROR] khong tim thay cot target")

# =========================================================================
#  PHAN 2 - TIEN XU LY (GIONG HET B2/B3 - phai khop so)
# =========================================================================
def prepare(df, tcol, dedup=True, noise="majority"):
    stats = {"n_raw": len(df)}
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
            df.loc[noisy_mask, tcol] = new_vals.to_numpy()
            stats["n_noisy_groups"] = int(mode_map.size)
            if dedup:
                n_before = len(df)
                df = df.drop_duplicates(keep="first").reset_index(drop=True)
                stats["n_collapsed"] = n_before - len(df)
    stats["n_final"] = len(df)
    return df, feats, stats

def encode(df, feats):
    X = df[feats].copy()
    for c in feats:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
    return X.astype(np.float64)

# =========================================================================
#  PHAN 3 - CAC BO CHON DAC TRUNG (fit tren data duoc dua vao)
# =========================================================================
def _corr_dedup(X: pd.DataFrame, thr: float = 0.95):
    """Loai dac trung trung lap: voi moi cap |r|>=thr, giu 1 bien (theo thu tu
    cot) va bo bien con lai. Tra (mask bo, danh sach ten giu)."""
    corr = X.corr().abs()
    n = len(corr.columns)
    drop = np.zeros(n, dtype=bool)
    cols = list(corr.columns)
    for i in range(n):
        if drop[i]:
            continue
        for j in range(i + 1, n):
            if drop[j]:
                continue
            if corr.iat[i, j] >= thr:
                drop[j] = True
    kept = [c for c, d in zip(cols, drop) if not d]
    return ~drop, kept

def select_features(method: str, X: pd.DataFrame, y: np.ndarray, k: int):
    """Chon 'k' dac trung. X, y = TAP TRAIN CUA FOLD (fit selector o day).
    Tra (list ten dac trung, giai thich)."""
    cols = list(X.columns)
    if method == "baseline" or k >= len(cols):
        return cols, "tat ca dac trung"
    if method == "variance":
        sel = VarianceThreshold(threshold=0.0).fit(X)
        keep = [c for c, v in zip(cols, sel.get_support()) if v]
        if len(keep) <= k:
            return keep, "variance (khong loai duoc)"
        # uu tien giu cac bien co bien phan lon nhat
        var = X[keep].var().sort_values(ascending=False)
        return list(var.index[:k]), "variance"
    if method == "corr_dedup":
        mask, kept = _corr_dedup(X, 0.95)
        if len(kept) <= k:
            return kept, "corr-dedup 0.95"
        # uu tien theo bien phan lon nhat trong nhom trung lap
        var = X[kept].var().sort_values(ascending=False)
        return list(var.index[:k]), "corr-dedup 0.95 + top-k variance"
    if method == "mutual_info":
        mi = mutual_info_classif(X, y, random_state=SEED, discrete_features=False)
        order = np.argsort(-mi)[:k]
        return [cols[i] for i in order], "mutual information top-k"
    if method == "anova_f":
        f, _ = f_classif(X, y)
        f = np.nan_to_num(f, nan=0.0, posinf=0.0)
        order = np.argsort(-f)[:k]
        return [cols[i] for i in order], "ANOVA F-test top-k"
    if method in ("xgb_gain", "rfe_xgb"):
        m = build_model(STRATEGY)
        m.fit(X, y)
        imp = getattr(m, "feature_importances_", None)
        if imp is None:
            imp = m.coef_[0]
        imp = np.abs(np.asarray(imp))
        order = np.argsort(-imp)
        keep = [cols[i] for i in order[:k]]
        if method == "rfe_xgb":
            return keep, "RFE theo thu tu gain importance cua XGBoost"
        return keep, "XGBoost gain importance top-k"
    raise ValueError(method)

METHODS = ["baseline", "variance", "corr_dedup", "mutual_info", "anova_f",
           "xgb_gain", "rfe_xgb"]

# =========================================================================
#  PHAN 4 - DANH GIA
# =========================================================================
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
    """Nguong toi uu F2 lop benh TREN VALIDATION - GIONG HET B2/B3:
    luoi 199 muc 0,01-0,99; so sanh bat nghiem ngat (>) khi duyet tang dan
    -> khi hoa lay nguong NHO nhat."""
    grid = np.linspace(0.01, 0.99, 199)
    best, best_f2 = 0.5, -1.0
    for t in grid:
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

# =========================================================================
#  PHAN 5 - MO HINH (A THAY HAM NAY)
# =========================================================================
class XGBBal(ClassifierMixin, BaseEstimator):
    """XGBoost + (tuy chon) class_weight='balanced' qua sample_weight (giong B2/B3)."""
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


def build_model(strategy="none"):
    """Model de xuat cua nhom = XGBoost. A sua ham nay de thay mo hinh; B khong sua.
    Dung tham so DA TUNE o B2/B3 (locked_config.json hoac hyperparams_search.csv);
    neu chua co thi gia tri mac dinh."""
    cw = "balanced" if strategy == "class_weight" else None
    if XGB_OK:
        if _TUNED_XGB is not None:
            kw = dict(n_estimators=int(_TUNED_XGB["n_estimators"]),
                      learning_rate=float(_TUNED_XGB["learning_rate"]),
                      max_depth=int(_TUNED_XGB["max_depth"]))
        else:
            kw = dict(n_estimators=300, learning_rate=0.1, max_depth=6)
        return XGBBal(balanced=(cw is not None), random_state=SEED, n_jobs=N_JOBS, **kw)
    n_est = int(_TUNED_RF["n_estimators"]) if _TUNED_RF is not None else 300
    md = (_TUNED_RF["max_depth"] if _TUNED_RF is not None else 12)
    if md is not None and pd.isna(md):
        md = None
    return RandomForestClassifier(n_estimators=n_est, max_depth=md,
                                  class_weight=cw, random_state=SEED, n_jobs=N_JOBS)

# =========================================================================
#  PHAN 6 - CHAY
# =========================================================================
def cv_feature_selection(Xtr, ytr, method, k, n_folds=N_FOLDS, seed=SEED):
    """N_FOLDS-fold stratified CV tren TRAIN. Selector FIT TRONG TUNG FOLD
    (khong dung toan bo tap train -> khong leakage).
    Tra (AP, recall, F1macro, std) trung binh qua cac fold."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aps, recs, f1s = [], [], []
    for a, b in skf.split(Xtr, ytr):
        Xa, ya = Xtr.iloc[a], ytr[a]
        Xb, yb = Xtr.iloc[b], ytr[b]
        try:
            feats, _ = select_features(method, Xa, ya, k)
        except Exception as e:
            print(f"    [WARN] selector '{method}' k={k} loi: {e}")
            continue
        if not feats:
            continue
        m = build_model(STRATEGY).fit(Xa[feats], ya)
        p = m.predict_proba(Xb[feats])[:, 1]
        yhat = (p >= 0.5).astype(int)
        aps.append(average_precision_score(yb, p))
        recs.append(recall_score(yb, yhat, pos_label=1, zero_division=0))
        f1s.append(f1_score(yb, yhat, average="macro"))
    if not aps:
        return None
    return {"cv_AP": round(float(np.mean(aps)), 4),
            "cv_AP_std": round(float(np.std(aps)), 4),
            "cv_recall_1": round(float(np.mean(recs)), 4),
            "cv_f1_macro": round(float(np.mean(f1s)), 4)}


def _setup(strict=False):
    """Doc du lieu + dung split cua B2/B3 (idx_*.npy), chan file cu khong khop.
    strict=True (pha TEST): bat buoc idx co san + khop SHA-256 du lieu va idx voi locked_config cua B2/B3."""
    path = find_csv()
    if path is None:
        raise SystemExit(f"[ERROR] khong tim thay {F_2L}. Add Input dataset vao notebook.")
    print(f"[OK] Du lieu: {path}")
    df_raw = pd.read_csv(path)
    tcol = find_target(df_raw)
    d, feats, st = prepare(df_raw, tcol, **BASE_PREP)
    print(f"[prep] raw={st['n_raw']:,} -> final={st['n_final']:,} "
          f"(giu du dong, khong dedup, giong B2/B3)")
    X = encode(d, feats)
    y = d[tcol].to_numpy()
    print(f"[data] X={X.shape} | ty le lop benh={y.mean():.4f}")

    B2B3_DIR = Path("report/results/B2_B3")
    src_base = B2B3_DIR if all((B2B3_DIR / f"idx_{k}.npy").exists()
                               for k in ("train", "val", "test")) else RESULTS
    idx_paths = {k: src_base / f"idx_{k}.npy" for k in ("train", "val", "test")}
    if all(p.exists() for p in idx_paths.values()):
        tr_i = np.load(idx_paths["train"]); va_i = np.load(idx_paths["val"])
        te_i = np.load(idx_paths["test"])
        n_idx = len(tr_i) + len(va_i) + len(te_i)
        if n_idx != len(y) or max(tr_i.max(), va_i.max(), te_i.max()) >= len(y):
            raise SystemExit(
                f"[ERROR] idx_*.npy ({n_idx:,} chi so) khong khop du lieu hien tai "
                f"({len(y):,} dong). Co the la file cu tu lan chay dedup. "
                f"Chay lai b2_b3_pipeline.py de tao lai idx_*.npy.")
        print(f"[split] DUNG LAI idx_*.npy tu {src_base} -> "
              f"train={len(tr_i):,} val={len(va_i):,} test={len(te_i):,} "
              f"(so lieu so sanh duoc)")
    else:
        if strict:
            raise SystemExit("[ERROR] pha TEST: thieu idx_*.npy cua B2/B3 -> khong duoc tach moi.")
        print("[WARN] khong co idx_*.npy cua B2/B3: B4 tu tach (chi cho DEV; B2/B3 phai tao idx truoc khi khoa)")
        from sklearn.model_selection import train_test_split
        tr_i, tmp_i = train_test_split(np.arange(len(y)), test_size=0.30,
                                       stratify=y, random_state=SEED)
        va_i, te_i = train_test_split(tmp_i, test_size=0.50,
                                      stratify=y[tmp_i], random_state=SEED)
        print(f"[split] khong co idx_*.npy -> tach moi (seed={SEED}): "
              f"train={len(tr_i):,} val={len(va_i):,} test={len(te_i):,}")
        B2B3_DIR.mkdir(parents=True, exist_ok=True)
        np.save(B2B3_DIR / "idx_train.npy", tr_i)
        np.save(B2B3_DIR / "idx_val.npy", va_i)
        np.save(B2B3_DIR / "idx_test.npy", te_i)
    # ---- doi chieu SHA-256 du lieu + idx voi locked_config.json cua B2/B3 ----
    from runlog import file_sha256, idx_digest
    sha, ixd = file_sha256(path), idx_digest(tr_i, va_i, te_i)
    print(f"[verify] sha256(data)={sha[:16]}... | idx_train={ixd['train'][:12]}...")
    from runlog import check_canonical
    check_canonical(sha, ixd, tr_i, va_i, te_i)
    if _B23_LOCK_P.exists():
        dd_ = json.loads(_B23_LOCK_P.read_text(encoding="utf-8")).get("data", {})
        if "sha256" not in dd_ or "idx_sha256" not in dd_:
            msg = "locked_config.json cua B2/B3 la ban cu (thieu sha256 day du / idx_sha256): chay lai B2/B3 dev."
            if strict: raise SystemExit("[ERROR] " + msg)
            print("[WARN] " + msg)
        elif sha != dd_["sha256"] or ixd != dd_["idx_sha256"]:
            raise SystemExit("[ERROR] du lieu hoac idx_*.npy KHAC voi B2/B3 (SHA-256 khong khop).")
        else:
            print("[verify] OK: du lieu + split khop B2/B3.")
    elif strict:
        raise SystemExit("[ERROR] pha TEST: thieu locked_config.json cua B2/B3 de doi chieu.")
    return dict(X=X, y=y, feats=feats, tr_i=tr_i, va_i=va_i, te_i=te_i, sha=sha, ixd=ixd)


def _fit_thr(Xtr, ytr, Xva, yva, fset):
    m = build_model(STRATEGY).fit(Xtr[fset], ytr)
    p_va = m.predict_proba(Xva[fset])[:, 1]
    return m, best_f2_threshold(yva, p_va)


# ---------------------------------------------------------------- DEV
def main_dev():
    t0 = time.time()
    print(f"[version] {CODE_VERSION} | PHASE=dev: KHONG dung TEST | strategy={STRATEGY}")
    S = _setup()
    X, y, feats = S["X"], S["y"], S["feats"]
    tr_i, va_i, te_i = S["tr_i"], S["va_i"], S["te_i"]
    Xtr, ytr = X.iloc[tr_i], y[tr_i]
    Xva, yva = X.iloc[va_i], y[va_i]
    print(f"[split] ty le lop benh (train/val): {ytr.mean():.4f} / {yva.mean():.4f}")

    # ---- 6.2 QUET TAC DUNG - PHUONG PHAP x k (CV tren train) ----
    print("\n" + "=" * 74)
    print("B4 - CHON LOC DAC TRUNG: phuong phap x so dac trung (CV tren TRAIN)")
    print("=" * 74)
    rows = []
    for method in METHODS:
        for k in K_GRID:
            if method == "baseline" and k != 21:
                continue
            t1 = time.time()
            r = cv_feature_selection(Xtr, ytr, method, k)
            if r is None:
                continue
            r.update({"method": method, "k": k,
                      "n_features_kept": k if method != "baseline" else len(feats),
                      "sec": round(time.time() - t1, 1)})
            rows.append(r)
            print(f"  [cv] {method:14s} k={k:>2d} | AP={r['cv_AP']:.4f} "
                  f"R1={r['cv_recall_1']:.3f} F1m={r['cv_f1_macro']:.3f} ({r['sec']}s)")
    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS / "b4_feature_selection_cv.csv", index=False)

    # ---- 6.3 CHON tap rut gon theo de cuong 2.2 (nho nhat trong dung sai) ----
    ref = grid[(grid["method"] == "baseline")].iloc[0]
    ref_ap = float(ref["cv_AP"])
    ok = grid[grid["cv_AP"] >= ref_ap - DELTA_TOL].copy()
    ok = ok.sort_values(["k", "cv_AP", "cv_recall_1"], ascending=[True, False, False])
    best = ok.iloc[0]
    best_method, best_k = best["method"], int(best["k"])
    d_ap = float(best["cv_AP"]) - ref_ap
    print(f"\n[CHON] method='{best_method}' k={best_k} | CV AP={best['cv_AP']} "
          f"(dAP vs 21 bien = {d_ap:+.4f}, tol={DELTA_TOL}) "
          f"recall_1={best['cv_recall_1']} F1macro={best['cv_f1_macro']}")
    pd.DataFrame([{"selected_method": best_method, "k": best_k,
                   "cv_AP": best["cv_AP"], "cv_recall_1": best["cv_recall_1"],
                   "cv_f1_macro": best["cv_f1_macro"],
                   "cv_AP_full21": ref_ap, "delta_AP_vs_full": round(d_ap, 4),
                   "delta_tol": DELTA_TOL,
                   "rule": "tap rut gon nho nhat co AP giam <= 0.01 tuyet doi so voi "
                           "21 bien (de cuong 2.2); sap xep theo k tang dan, cv_AP giam dan, cv_recall_1 giam dan",
                   "strategy": STRATEGY, "seed": SEED, "n_folds": N_FOLDS}]
                  ).to_csv(RESULTS / "b4_selected_config.csv", index=False)

    # ---- 6.4 FIT selector tren TOAN BO TRAIN -> tap cuoi + tap k=15 (XGBoost gain) ----
    final_feats, how = select_features(best_method, Xtr, ytr, best_k)
    print(f"[final] selector '{best_method}' ({how}) -> {len(final_feats)} dac trung: {final_feats}")
    pd.DataFrame({"feature": final_feats, "selected_by": best_method, "k": best_k,
                  "n_selected": len(final_feats)}).to_csv(RESULTS / "b4_selected_features.csv", index=False)
    k_small = max(k for k in K_GRID if k != 21)
    feats_k, _ = select_features("xgb_gain", Xtr, ytr, k_small)
    pd.DataFrame({"feature": feats_k, "selected_by": "xgb_gain", "k": k_small,
                  "n_selected": len(feats_k)}).to_csv(RESULTS / f"b4_k{k_small}_features.csv", index=False)
    print(f"[final] tap k={k_small} (xgb_gain, {len(feats_k)} bien): {feats_k}")

    # ---- 6.5 VAL: nguong F2 cho tung tap (CHUA cham TEST) ----
    print("\n" + "=" * 74 + "\nVAL: fit TRAIN -> nguong F2 tren VAL (chua cham TEST)\n" + "=" * 74)
    sets = {"all_features": list(feats), "selected": list(final_feats)}
    if 0 < len(feats_k) < len(feats):
        sets[f"k{k_small}_xgb_gain"] = list(feats_k)
    thr_lock, val_rows = {}, []
    for name, fset in sets.items():
        m, thr = _fit_thr(Xtr, ytr, Xva, yva, fset)
        thr_lock[name] = float(thr)
        p_va = m.predict_proba(Xva[fset])[:, 1]
        for rule, t in (("thr_0.5", 0.5), (THR_RULE, thr)):
            met = metrics_at_threshold(yva, p_va, t)
            met.update({"feature_set": name, "n_features": len(fset),
                        "strategy": STRATEGY, "threshold_rule": rule})
            val_rows.append(met)
            print(f"[val] {name:18s} n_feat={len(fset):>2d} {rule:14s} AP={met['AP']:.4f} "
                  f"R1={met['recall_1']:.3f} F2={met['f2_class1']:.3f} AUC={met['auc_roc']:.3f}")
    pd.DataFrame(val_rows).to_csv(RESULTS / "b4_val_metrics.csv", index=False)

    # ---- 6.7 PERMUTATION IMPORTANCE tren VAL (giai thich, khong dung de chon) ----
    print("\n" + "=" * 74 + "\nPERMUTATION IMPORTANCE (tập val, 15 lần lặp)\n" + "=" * 74)
    imp = None
    try:
        from sklearn.inspection import permutation_importance
        m = build_model(STRATEGY).fit(Xtr[final_feats], ytr)
        pi = permutation_importance(m, Xva[final_feats], yva, n_repeats=15,
                                    random_state=SEED, scoring="average_precision",
                                    n_jobs=N_JOBS)
        imp = pd.DataFrame({"feature": final_feats,
                            "imp_mean": pi.importances_mean.round(4),
                            "imp_std": pi.importances_std.round(4)})
        imp = imp.sort_values("imp_mean", ascending=False)
        imp.to_csv(RESULTS / "b4_permutation_importance.csv", index=False)
        print(imp.to_string(index=False))
    except Exception as e:
        print(f"[perm] bo qua: {e}")
    try:
        make_figures(grid, final_feats, imp)
    except Exception as e:
        print(f"[fig] bo qua: {e}")

    lock = {"code_version": CODE_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": runlog.collect_env_versions(),
            "strategy": STRATEGY, "seed": SEED, "n_folds": N_FOLDS, "beta": BETA,
            "xgb_params": (None if _TUNED_XGB is None else
                           {"n_estimators": int(_TUNED_XGB["n_estimators"]),
                            "learning_rate": float(_TUNED_XGB["learning_rate"]),
                            "max_depth": int(_TUNED_XGB["max_depth"])}),
            "selected_method": best_method, "k": best_k,
            "feature_sets": sets, "thresholds_val_maxF2": thr_lock,
            "n_rows": int(len(y)), "n_train": int(len(tr_i)), "n_val": int(len(va_i)),
            "n_test": int(len(te_i))}
    lock["data_sha256"], lock["idx_sha256"] = S["sha"], S["ixd"]
    LOCK_B4.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 74)
    print(f"[LOCK] da ghi {LOCK_B4}")
    print(f"[OK] DEV XONG sau {time.time()-t0:.0f}s. TEST CHUA DUOC CHAM.")
    print("     Khi nhom KHOA -> dat B_PHASE=test va chay lai (chi MOT LAN).")
    print("=" * 74)


# ---------------------------------------------------------------- TEST
def main_test():
    t0 = time.time()
    print(f"[version] {CODE_VERSION} | PHASE=test: danh gia TEST theo cau hinh da khoa")
    if not LOCK_B4.exists():
        raise SystemExit(f"[ERROR] chua co {LOCK_B4}. Chay B_PHASE=dev truoc va de nhom khoa.")
    if TEST_DONE_B4.exists() and os.environ.get("B_ALLOW_RETEST") != "1":
        raise SystemExit(f"[ERROR] TEST B4 da duoc chay ({TEST_DONE_B4}). Chay lai can ly do "
                         "ro rang va dat B_ALLOW_RETEST=1.")
    lock = json.loads(LOCK_B4.read_text(encoding="utf-8"))
    if lock["strategy"] != STRATEGY:
        raise SystemExit(f"[ERROR] strategy hien tai '{STRATEGY}' != strategy khoa '{lock['strategy']}'.")
    S = _setup(strict=True)
    X, y = S["X"], S["y"]
    tr_i, va_i, te_i = S["tr_i"], S["va_i"], S["te_i"]
    if lock.get("data_sha256") != S["sha"] or lock.get("idx_sha256") != S["ixd"]:
        raise SystemExit("[ERROR] SHA-256 du lieu/idx khac luc khoa B4 -> dung lai.")
    if (len(tr_i), len(va_i), len(te_i)) != (lock["n_train"], lock["n_val"], lock["n_test"]):
        raise SystemExit("[ERROR] kich thuoc split khac luc khoa -> dung lai.")
    Xtr, ytr = X.iloc[tr_i], y[tr_i]
    Xva, yva = X.iloc[va_i], y[va_i]
    Xte, yte = X.iloc[te_i], y[te_i]

    print("\n" + "=" * 74 + "\nTEST (MOT LAN): tap dac trung da KHOA, nguong da KHOA\n" + "=" * 74)
    proba, final_rows = {}, []
    for name, fset in lock["feature_sets"].items():
        m = build_model(STRATEGY).fit(Xtr[fset], ytr)
        thr = float(lock["thresholds_val_maxF2"][name])
        thr_re = best_f2_threshold(yva, m.predict_proba(Xva[fset])[:, 1])
        if abs(thr_re - thr) > 1e-9:
            print(f"[WARN] {name}: nguong tai lap {thr_re:.4f} != nguong khoa {thr:.4f} (dung nguong KHOA)")
        p_te = m.predict_proba(Xte[fset])[:, 1]
        proba[name] = p_te
        for rule, t in (("thr_0.5", 0.5), (THR_RULE, thr)):
            met = metrics_at_threshold(yte, p_te, t)
            met.update({"feature_set": name, "n_features": len(fset),
                        "strategy": STRATEGY, "threshold_rule": rule})
            final_rows.append(met)
            print(f"[test] {name:18s} n_feat={len(fset):>2d} {rule:14s} AP={met['AP']:.4f} "
                  f"R1={met['recall_1']:.3f} P1={met['precision_1']:.3f} F2={met['f2_class1']:.3f} "
                  f"F1m={met['f1_macro']:.3f} AUC={met['auc_roc']:.3f} MCC={met['mcc']:.3f}")
    pd.DataFrame(final_rows).to_csv(RESULTS / "b4_final_test_metrics.csv", index=False)

    if not FAST:
        print("\n" + "=" * 74 + f"\nPAIRED BOOTSTRAP ({N_BOOT} lan) tren TEST\n" + "=" * 74)
        boot_rows = []

        def _add(name, a, b, note):
            dlt, lo, hi, p = paired_bootstrap(yte, proba[a], proba[b])
            sig = "DANG KE" if (lo > 0 or hi < 0) else "KHONG DU BA CHUNG"
            print(f"[boot] {name:26s} dAP={dlt:+.4f} 95%CI[{lo:+.4f},{hi:+.4f}] "
                  f"p={'<0.001' if p < 0.001 else f'{p:.3f}'} -> {sig}")
            boot_rows.append({"comparison": name, "delta_AP": round(dlt, 4),
                              "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                              "p_value": round(p, 4), "significant": sig,
                              "n_boot": N_BOOT, "note": note})

        kk = [n for n in proba if n.startswith("k") and "xgb_gain" in n]
        if kk:
            k_small = int(kk[0][1:].split("_")[0])
            _add(f"k{k_small}_vs_k21", kk[0], "all_features",
                 "tap rut gon theo de cuong 2.2 (top-gain XGBoost) vs day du 21")
        n_sel = len(lock["feature_sets"]["selected"])
        if n_sel < len(lock["feature_sets"]["all_features"]):
            _add("selected_vs_all_features", "selected", "all_features", "tap da chon it hon 21 dac trung")
        else:
            boot_rows.append({"comparison": "selected_vs_all_features", "delta_AP": 0.0, "ci_low": 0.0,
                              "ci_high": 0.0, "p_value": 1.0, "significant": "KHONG DU BA CHUNG",
                              "n_boot": N_BOOT, "note": "BO QUA: tap chon trung 21 dac trung"})
        pd.DataFrame(boot_rows).to_csv(RESULTS / "b4_bootstrap_ci.csv", index=False)

    TEST_DONE_B4.write_text(json.dumps({
        "code_version": CODE_VERSION, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lock_file": str(LOCK_B4), "n_test": int(len(yte)),
        "note": "TEST B4 da chay. Chay lai can B_ALLOW_RETEST=1 va phai ghi ly do vao bao cao."},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 74)
    print(f"[OK] TEST XONG sau {time.time()-t0:.0f}s -> {RESULTS}/ (da ghi {TEST_DONE_B4.name})")
    print("=" * 74)


def main():
    from runlog import setup_run_log, block_test_phase
    block_test_phase(PHASE)
    setup_run_log(RESULTS, PHASE, {"code_version": CODE_VERSION, "phase": PHASE, "seed": SEED,
                                   "n_folds": N_FOLDS, "n_boot": N_BOOT, "fast": FAST,
                                   "beta(F2)": BETA, "n_jobs": N_JOBS})
    if PHASE == "dev":
        main_dev()
    elif PHASE == "test":
        main_test()
    else:
        raise SystemExit(f"[ERROR] B_PHASE='{PHASE}' khong hop le (dung 'dev' hoac 'test').")


def make_figures(grid, final_feats, imp):
    os.environ["MPLBACKEND"] = "Agg"   # xem ghi chú ở make_report_figures.py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight",
                         "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # (a) AP theo phuong phap x k
    fig, ax = plt.subplots(figsize=(11, 5))
    for method in METHODS:
        sub = grid[grid["method"] == method].sort_values("k")
        if sub.empty:
            continue
        ax.plot(sub["k"], sub["cv_AP"], marker="o", lw=1.8, label=method)
    ax.set_xlabel("Số đặc trưng giữ lại (k)")
    ax.set_ylabel("CV Average Precision (AP)")
    ax.set_title("(a) B4 – AP theo phương pháp chọn lọc × số đặc trưng\n"
                 f"({N_FOLDS}-fold stratified CV trên tập train; selector fit trong từng fold)")
    ax.legend(fontsize=9, ncol=2)
    fig.savefig(FIGURES / "b4_feature_selection.png"); plt.close(fig)
    print(f"  [OK] {FIGURES / 'b4_feature_selection.png'}")

    # (b) permutation importance cua tap da chon
    if imp is not None and len(imp):
        fig, ax = plt.subplots(figsize=(9, 5))
        sub = imp.sort_values("imp_mean")
        ax.barh(sub["feature"], sub["imp_mean"], xerr=sub["imp_std"],
                color="#C44E52", alpha=0.9, capsize=3)
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("Giảm AP khi hoán đổi ngẫu nhiên (permutation importance)")
        ax.set_title(f"(b) B4 – Tầm quan trọng của {len(imp)} đặc trưng được chọn\n"
                     "(đánh giá trên tập validation, scoring = average_precision)")
        fig.savefig(FIGURES / "b4_selected_importance.png"); plt.close(fig)
        print(f"  [OK] {FIGURES / 'b4_selected_importance.png'}")


if __name__ == "__main__":
    main()
