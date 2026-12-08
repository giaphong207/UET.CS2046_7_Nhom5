#!/usr/bin/env python3
"""qa_a_dev.py (v0.1) - D: kiem tra DOC LAP thu muc ket qua A4 V4 DEV (chi train/validation).

Chi dung numpy, pandas, scikit-learn. KHONG import code cua A/B/C va KHONG unpickle fitted_models.joblib.
Tu tinh lai moi thu co the tinh tu file ket qua; khong tin cac con so A ghi san.

  python qa_a_dev.py --dev-dir <A4_V4_DEV_dir> [--data CSV] [--ref-split-npz NPZ]
         [--protocol protocol_v4.json] [--lock requirements-lock.txt]
         [--approval approval.json --author "ten tac gia code"] [--manifest-sha SHA256]
         [--official] [--report out.json]

Nhom kiem tra:
  1 Tap file & dau vet test      5 Du doan validation, AP tinh lai
  2 Toan ven (inventory, lock)   6 Nguong F2 (luoi 199, hoa -> nho nhat)
  3 Split & nhan (--data)        7 Bang chi so validation (tp/fp/fn/tn, F1, F2, MCC...)
  4 Luoi 32 cau hinh, fold CV    8 FINAL / REDUCED (V4), dung sai 1e-12
                                 9 Moi truong, phe duyet, protocol
--official: bat buoc CSV chuan, archive split chuan, Python 3.13.18, 177.576/38.052/38.052.
Ma thoat 1 neu co FAIL. Day la kiem tra tinh toan lai, khong thay the doc ma, khong phai chu ky.
Chua duoc thu tren ket qua that cua A (chi thu tren artifact tong hop).
"""
import argparse
import hashlib
import itertools
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

CANON_CSV = '19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0'
CANON_NPZ = '26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
CANON_LOCK = '6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d'
CANON_SIZES = (177576, 38052, 38052)
SCOPE = 'DEV_TRAIN_VALIDATION_ONLY'
TARGET = 'Diabetes_binary'
GRID = np.linspace(0.01, 0.99, 199)
MODELS = ('B0', 'B1', 'B2', 'B3', 'A1', 'A2', 'A3-21', 'A3-15', 'A3-10', 'A3-5')
CANDS = ('B1', 'B2', 'B3', 'A2', 'A3-15', 'A3-10', 'A3-5')
FEATS = {'B1': 21, 'B2': 21, 'B3': 21, 'A2': 21, 'A3-15': 15, 'A3-10': 10, 'A3-5': 5}
PAIRS = ('B2_minus_B1', 'B3_minus_B1', 'A1_minus_B3', 'REDUCED_minus_A2', 'FINAL_minus_B3')
GRIDS = {
    'B1': [{'C': c} for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)],
    'B2': [dict(n_estimators=n, max_depth=d) for n, d in itertools.product((200, 300), (8, 12, 16, 20, None))],
    'B3': [dict(n_estimators=n, learning_rate=lr, max_depth=d)
           for n, lr, d in itertools.product((150, 300), (0.05, 0.1, 0.2), (4, 6))],
}
REQUIRED = ['manifest.json', 'environment.json', 'versions.txt', 'runtime_config.json', 'dataset_audit.json',
            'requirements-lock.txt', 'split_indices.npz', 'cv_fold_indices.npz', 'cv_results.csv',
            'validation_metrics.csv', 'validation_reference_metrics.csv', 'validation_predictions.npz',
            'threshold_search.json', 'feature_selection_cv.csv', 'feature_selection_folds.json',
            'feature_rankings.json', 'feature_sets.json', 'selection.json', 'selection_lock.json',
            'fitted_models.joblib', 'artifact_inventory.json', 'execution.log', 'README.md']


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, name, detail=''):
        self.rows.append(dict(status=status, check=name, detail=detail))
        print('[%-4s] %s%s' % (status, name, (' - ' + detail) if detail else ''))

    def count(self, status):
        return sum(r['status'] == status for r in self.rows)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.asarray(a, dtype='<i8').tobytes(order='C')).hexdigest()


def jl(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def guard(rep, name):
    """Chay mot nhom kiem tra; loi bat ngo -> FAIL, khong lam dung ca bao cao."""
    def deco(fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            rep.add('FAIL', name, 'loi khi kiem: %s: %s' % (type(e).__name__, e))
            return None
    return deco


def f1_of(tp, fp, fn):
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0


def conf(y, p, t):
    pred = p >= t
    pos = y == 1
    return (int((~pred & ~pos).sum()), int((pred & ~pos).sum()), int((~pred & pos).sum()), int((pred & pos).sum()))


def metrics(y, p, t):
    tn, fp, fn, tp = conf(y, p, t)
    d = lambda a, b: float(a / b) if b else 0.0  # noqa: E731
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    rec, spec = d(tp, tp + fn), d(tn, tn + fp)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=d(tp + tn, tp + tn + fp + fn), precision=d(tp, tp + fp),
                recall=rec, specificity=spec, f1=f1_of(tp, fp, fn), f2=d(5 * tp, 5 * tp + 4 * fn + fp),
                f1_macro=(f1_of(tp, fp, fn) + f1_of(tn, fn, fp)) / 2,
                mcc=float((tp * tn - fp * fn) / den) if den else 0.0, balanced_accuracy=(rec + spec) / 2,
                average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)))


def f2_curve(y, p):
    pos = y == 1
    out = np.zeros(len(GRID))
    for i, t in enumerate(GRID):
        pred = p >= t
        tp = int((pred & pos).sum())
        fp = int((pred & ~pos).sum())
        fn = int((~pred & pos).sum())
        den = 5 * tp + 4 * fn + fp
        out[i] = 5 * tp / den if den else 0.0
    return out


def parse_lock(path):
    pk = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        m = re.match(r'^\s*([A-Za-z0-9_.\-]+)==([^\s;\\]+)', line)
        if m:
            pk[re.sub(r'[-_.]+', '-', m.group(1)).lower()] = m.group(2)
    return pk


def norm(n):
    return re.sub(r'[-_.]+', '-', n).lower()


def verify(dev, data=None, ref_npz=None, protocol=None, lock=None, approval=None, author=None,
           manifest_sha=None, official=False):
    rep = Report()
    D = Path(dev)
    ctx = {}

    # ---- 1. tap file, dau vet test ------------------------------------------------------------
    present = sorted(p.name for p in D.iterdir() if p.is_file()) if D.is_dir() else []
    missing = [n for n in REQUIRED if n not in present]
    rep.add('PASS' if not missing else 'FAIL', 'Du 23 file theo hop dong artifact', 'thieu: ' + ', '.join(missing) if missing else '')
    extra = [n for n in present if n not in REQUIRED]
    rep.add('PASS' if not extra else 'WARN', 'Khong co file ngoai hop dong', ', '.join(extra))
    testy = [n for n in present if 'test' in n.lower() or 'held' in n.lower()]
    rep.add('PASS' if not testy else 'FAIL', 'Khong co file/ten lien quan test hay held-out', ', '.join(testy))
    if missing and any(n in missing for n in ('manifest.json', 'selection.json', 'validation_predictions.npz')):
        rep.add('FAIL', 'Thieu file cot loi, dung kiem tra tiep')
        return rep

    @guard(rep, 'Doc manifest/selection')
    def _load():
        ctx['man'] = jl(D / 'manifest.json')
        ctx['sel'] = jl(D / 'selection.json')
        ctx['inv'] = jl(D / 'artifact_inventory.json')
        ctx['lock'] = jl(D / 'selection_lock.json')
        return True
    if not ctx.get('lock'):
        return rep
    man, sel, inv, lk = ctx['man'], ctx['sel'], ctx['inv'], ctx['lock']

    # ---- 2. toan ven ----------------------------------------------------------------------------
    rep.add('PASS' if man.get('scope') == SCOPE and lk.get('scope') == SCOPE else 'FAIL', 'Pham vi = ' + SCOPE)
    flags = ('held_out_prediction_performed', 'held_out_evaluation_performed',
             'test_derived_selection_performed', 'official_a4_a5_test_complete')
    rep.add('PASS' if all(man.get(f) is False for f in flags) else 'FAIL', 'Manifest khang dinh khong cham test/held-out',
            ', '.join('%s=%s' % (f, man.get(f)) for f in flags))
    rep.add('PASS' if man.get('artifact_sha256') == inv else 'FAIL', 'manifest.artifact_sha256 == artifact_inventory.json')
    expected_names = sorted(set(present) - {'manifest.json', 'artifact_inventory.json'})
    rep.add('PASS' if sorted(inv) == expected_names else 'FAIL', 'Inventory liet ke dung tap file (tru manifest, inventory)',
            '' if sorted(inv) == expected_names else 'lech: %s' % sorted(set(inv) ^ set(expected_names)))
    bad = [n for n, h in inv.items() if not (D / n).is_file() or sha_file(D / n) != h]
    rep.add('PASS' if not bad else 'FAIL', 'SHA-256 tung file khop inventory', ', '.join(bad))
    rep.add('PASS' if sha_file(D / 'artifact_inventory.json') == man.get('artifact_inventory_sha256') else 'FAIL',
            'SHA inventory == manifest.artifact_inventory_sha256')
    rep.add('PASS' if sha_file(D / 'selection_lock.json') == man.get('selection_lock_sha256') else 'FAIL',
            'SHA selection_lock == manifest.selection_lock_sha256')
    badlock = [n for n, h in lk.get('artifacts', {}).items() if inv.get(n) != h]
    rep.add('PASS' if lk.get('artifacts') and not badlock else 'FAIL', 'selection_lock.artifacts khop inventory', ', '.join(badlock))
    rep.add('PASS' if lk.get('selection') == sel else 'FAIL', 'selection_lock.selection == selection.json')
    rep.add('PASS' if lk.get('subject', {}).get('source') == man.get('source_identity') else 'FAIL',
            'Subject trong lock khop source_identity trong manifest')
    digest = sha_file(D / 'manifest.json')
    rep.add('INFO', 'manifest.json SHA-256 (DANG DOC LAP VAO NHOM ngay khi chay xong)', digest)
    if manifest_sha:
        rep.add('PASS' if digest == manifest_sha.lower() else 'FAIL', 'manifest SHA khop gia tri da dang doc lap')
    else:
        rep.add('WARN', 'Chua co --manifest-sha doc lap: manifest tu chung nhan, can mot ban digest ngoai ket qua')

    # ---- 3. split & nhan -------------------------------------------------------------------------
    y_all = None
    if data:
        csv_sha = sha_file(data)
        rep.add('PASS' if csv_sha == man.get('dataset_sha256') else 'FAIL', 'SHA CSV == manifest.dataset_sha256')
        if official:
            rep.add('PASS' if csv_sha == CANON_CSV else 'FAIL', 'CSV la ban chuan (19f367e3...)')
        df = pd.read_csv(data, usecols=[TARGET])
        y_all = df[TARGET].to_numpy().astype(int)
    elif official:
        rep.add('FAIL', '--official can --data')

    @guard(rep, 'Split')
    def _split():
        z = np.load(D / 'split_indices.npz', allow_pickle=False)
        sp = {k: np.asarray(z[k], dtype=np.int64) for k in ('train', 'validation', 'test')}
        ctx['sp'] = sp
        s = sha_file(D / 'split_indices.npz')
        rep.add('PASS' if s == man.get('split_sha256') else 'FAIL', 'SHA split_indices.npz == manifest.split_sha256')
        if official:
            rep.add('PASS' if s == CANON_NPZ else 'FAIL', 'Archive split la ban chuan (26f95eee...)')
        sizes = tuple(len(sp[k]) for k in ('train', 'validation', 'test'))
        total = sum(sizes)
        if official:
            rep.add('PASS' if sizes == CANON_SIZES else 'FAIL', 'Kich thuoc 177.576/38.052/38.052', str(sizes))
        else:
            rep.add('INFO', 'Kich thuoc split', str(sizes))
        allx = np.concatenate([sp['train'], sp['validation'], sp['test']])
        rep.add('PASS' if len(np.unique(allx)) == total and (np.sort(allx) == np.arange(total)).all() else 'FAIL',
                'Ba tap roi nhau va phu du 0..N-1')
        if y_all is not None:
            rep.add('PASS' if len(y_all) == total else 'FAIL', 'So dong CSV == tong split', '%d vs %d' % (len(y_all), total))
        if ref_npz:
            r = np.load(ref_npz, allow_pickle=False)
            ok = all(np.array_equal(sp[k], np.asarray(r[k])) for k in ('train', 'validation', 'test'))
            rep.add('PASS' if ok else 'FAIL', 'Split trung tung phan tu voi kho tham chieu')
        return True

    audit = jl(D / 'dataset_audit.json') if (D / 'dataset_audit.json').is_file() else {}
    if y_all is not None and audit:
        ok = audit.get('rows') == len(y_all) and audit.get('positive_count') == int(y_all.sum())
        rep.add('PASS' if ok else 'FAIL', 'dataset_audit.rows / positive_count khop CSV',
                'rows=%s pos=%s' % (audit.get('rows'), audit.get('positive_count')))

    # ---- 4. luoi cau hinh, fold CV ------------------------------------------------------------------
    @guard(rep, 'cv_results')
    def _cv():
        cv = pd.read_csv(D / 'cv_results.csv')
        n_exp = sum(len(g) for g in GRIDS.values())
        rep.add('PASS' if len(cv) == n_exp else 'FAIL', 'cv_results co %d cau hinh (10+10+12)' % n_exp, 'co %d' % len(cv))
        bad, wrong_param, winners = [], [], {}
        for fam, grid in GRIDS.items():
            sub = cv[cv['model'] == fam].reset_index(drop=True)
            ids = ['%s-%02d' % (fam, i) for i in range(len(grid))]
            if list(sub['configuration_id']) != ids:
                bad.append(fam + ':id/thu tu')
                continue
            for i, r in sub.iterrows():
                if json.loads(r['parameters']) != grid[i]:
                    wrong_param.append(r['configuration_id'])
                folds = np.array([r['fold_%d_ap' % j] for j in range(3)], dtype=float)
                if (not np.isfinite(folds).all() or abs(folds.mean() - r['mean_cv_ap']) > 1e-12
                        or abs(folds.std() - r['std_cv_ap']) > 1e-12):
                    bad.append(r['configuration_id'] + ':mean/std')
            winners[fam] = (ids[int(np.argmax(sub['mean_cv_ap'].to_numpy()))], grid[int(np.argmax(sub['mean_cv_ap'].to_numpy()))])
        rep.add('PASS' if not wrong_param else 'FAIL', 'Tham so tung cau hinh dung gia tri va thu tu da khoa', ', '.join(wrong_param))
        rep.add('PASS' if not bad else 'FAIL', 'mean/std AP tinh lai tu 3 fold khop file', ', '.join(bad))
        sc = sel.get('selected_configs', {})
        bw = [f for f, (cid, prm) in winners.items()
              if sc.get(f, {}).get('configuration_id') != cid or sc.get(f, {}).get('params') != prm]
        rep.add('PASS' if not bw else 'FAIL', 'Cau hinh thang (mean CV-AP lon nhat, hoa -> cau hinh dau) khop selection.json', ', '.join(bw))
        for f, (cid, prm) in winners.items():
            rep.add('INFO', 'Cau hinh thang %s' % f, '%s %s' % (cid, json.dumps(prm)))
        return True

    @guard(rep, 'Fold CV')
    def _folds():
        sp = ctx.get('sp')
        if sp is None:
            return None
        z = np.load(D / 'cv_fold_indices.npz', allow_pickle=False)
        tr = sp['train']
        vals = []
        ok_struct = True
        for i in range(3):
            ft, fv = np.asarray(z['fold_%d_train' % i]), np.asarray(z['fold_%d_validation' % i])
            vals.append(fv)
            ok_struct &= (len(np.intersect1d(ft, fv)) == 0 and np.array_equal(np.sort(np.concatenate([ft, fv])), np.sort(tr)))
        allv = np.concatenate(vals)
        ok_struct &= len(np.unique(allv)) == len(tr) and np.array_equal(np.sort(allv), np.sort(tr))
        rep.add('PASS' if ok_struct else 'FAIL', 'Fold: moi fold train+val = tap train, 3 val roi nhau va phu du')
        if y_all is not None:
            exact = True
            for i, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(tr)), y_all[tr])):
                exact &= np.array_equal(z['fold_%d_train' % i], tr[a]) and np.array_equal(z['fold_%d_validation' % i], tr[b])
            rep.add('PASS' if exact else 'FAIL', 'Fold == StratifiedKFold(3, shuffle, seed 42) tinh lai tu nhan train')
        else:
            rep.add('SKIP', 'Tinh lai fold tu nhan (can --data)')
        hs = man.get('cv_fold_indices_sha256', {})
        badh = [n for n in z.files if hs.get(n) != sha_arr(z[n])]
        rep.add('PASS' if not badh and set(hs) == set(z.files) else 'WARN', 'Hash fold trong manifest khop tinh lai', ', '.join(badh))
        ctx['fold_val'] = vals
        return True

    # ---- 5. du doan validation -----------------------------------------------------------------------
    @guard(rep, 'Du doan validation')
    def _pred():
        z = np.load(D / 'validation_predictions.npz', allow_pickle=False)
        miss = [m for m in MODELS if m not in z.files]
        rep.add('PASS' if not miss and 'y_true' in z.files and 'row_index' in z.files else 'FAIL',
                'validation_predictions co row_index, y_true va 10 vector xac suat', ', '.join(miss))
        if miss:
            return None
        y, ri = np.asarray(z['y_true']).astype(int), np.asarray(z['row_index'])
        P = {m: np.asarray(z[m], dtype=float) for m in MODELS}
        ctx.update(y=y, P=P)
        sp = ctx.get('sp')
        if sp is not None:
            rep.add('PASS' if np.array_equal(ri, sp['validation']) else 'FAIL', 'row_index == tap validation cua split (dung thu tu)')
        if y_all is not None:
            rep.add('PASS' if np.array_equal(y, y_all[ri]) else 'FAIL', 'y_true == nhan trong CSV tai row_index')
        rep.add('PASS' if set(np.unique(y)) == {0, 1} else 'FAIL', 'Validation co du hai lop', 'duong=%d/%d' % (int(y.sum()), len(y)))
        okp = all(len(p) == len(y) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() for p in P.values())
        rep.add('PASS' if okp else 'FAIL', 'Moi vector xac suat: dung do dai, huu han, trong [0,1]')
        rep.add('PASS' if np.array_equal(P['A1'], P['A2']) else 'FAIL', 'A2 dung chung diem so voi A1 (alias)')
        rep.add('PASS' if np.ptp(P['B0']) == 0 else 'FAIL', 'B0 Dummy: diem so hang so')
        ap = {m: float(average_precision_score(y, P[m])) for m in MODELS}
        ctx['ap'] = ap
        sa, ma = sel.get('validation_ap', {}), man.get('validation_ap', {})
        bad = [m for m in MODELS if abs(ap[m] - sa.get(m, np.nan)) > 1e-12 or abs(ap[m] - ma.get(m, np.nan)) > 1e-12]
        rep.add('PASS' if not bad else 'FAIL', 'AP validation tinh lai khop selection.json va manifest', ', '.join(bad))
        rep.add('PASS' if abs(ap['B0'] - y.mean()) < 1e-9 else 'FAIL', 'AP cua Dummy = ty le duong', '%.6f vs %.6f' % (ap['B0'], y.mean()))
        for m in MODELS:
            rep.add('INFO', 'AP validation %s' % m, '%.6f' % ap[m])
        return True

    # ---- 6. nguong F2 ---------------------------------------------------------------------------------
    @guard(rep, 'Nguong F2')
    def _thr():
        y, P = ctx['y'], ctx['P']
        ts = jl(D / 'threshold_search.json')
        thr, bad, near = {}, [], []
        for m in MODELS:
            c = f2_curve(y, P[m])
            ix = int(np.argmax(c))
            thr[m] = float(GRID[ix])
            t = ts.get(m, {})
            if (not np.allclose(t.get('grid', []), GRID, atol=1e-12) or len(t.get('f2_values', [])) != 199
                    or not np.allclose(t['f2_values'], c, atol=1e-12)):
                bad.append(m + ':f2_values')
            if t.get('winner_grid_index') != ix or abs(t.get('threshold', -1) - thr[m]) > 1e-12:
                (near if abs(c[t.get('winner_grid_index', 0)] - c[ix]) < 1e-12 else bad).append(m + ':ix')
            if abs(sel.get('thresholds', {}).get(m, -1) - thr[m]) > 1e-12 or abs(man.get('thresholds', {}).get(m, -1) - thr[m]) > 1e-12:
                bad.append(m + ':selection/manifest')
        rep.add('PASS' if not bad else 'FAIL', 'Nguong F2 tinh lai (luoi 199, hoa -> nho nhat) khop threshold_search/selection/manifest', ', '.join(bad))
        if near:
            rep.add('WARN', 'Hoa gan bang (<1e-12) nhung chi so khac nhau', ', '.join(near))
        rep.add('PASS' if thr['A1'] == thr['A2'] else 'FAIL', 'A1 va A2 cung nguong F2 (cung diem so)')
        ctx['thr'] = thr
        return True

    # ---- 7. bang chi so --------------------------------------------------------------------------------
    @guard(rep, 'Bang chi so')
    def _tab():
        y, P, thr = ctx['y'], ctx['P'], ctx['thr']
        cols = ['tn', 'fp', 'fn', 'tp', 'accuracy', 'precision', 'recall', 'specificity', 'f1', 'f2', 'f1_macro', 'mcc',
                'balanced_accuracy', 'average_precision', 'roc_auc']
        for fname, rule in (('validation_metrics.csv', lambda m: 0.5 if m == 'A1' else thr[m]),
                            ('validation_reference_metrics.csv', lambda m: 0.5)):
            t = pd.read_csv(D / fname)
            bad = []
            if sorted(t['model']) != sorted(MODELS):
                bad.append('tap mo hinh')
            for _, r in t.iterrows():
                m = r['model']
                if m not in P:
                    continue
                want = metrics(y, P[m], rule(m))
                if abs(r['threshold'] - rule(m)) > 1e-12:
                    bad.append(m + ':threshold')
                for c in cols:
                    if abs(float(r[c]) - want[c]) > (0 if c in ('tn', 'fp', 'fn', 'tp') else 1e-9):
                        bad.append('%s:%s' % (m, c))
            rep.add('PASS' if not bad else 'FAIL', '%s tinh lai tu xac suat khop (nguong %s)' % (
                fname, 'A1=0.5, con lai=F2' if 'reference' not in fname else '0.5'), ', '.join(bad[:8]))
        w = pd.read_csv(D / 'validation_metrics.csv').set_index('model')
        for m in ('B1', 'B2', 'B3', 'A1', 'A2'):
            rep.add('INFO', 'F2 / recall / precision %s' % m, '%.4f / %.4f / %.4f' % (w.loc[m, 'f2'], w.loc[m, 'recall'], w.loc[m, 'precision']))
        return True

    # ---- 7b. chon dac trung ----------------------------------------------------------------------------
    @guard(rep, 'Chon dac trung')
    def _feat():
        fs = jl(D / 'feature_sets.json')
        names = sorted(fs['B3'])
        ok = len(names) == 21 and all(sorted(fs[m]) == names for m in ('B0', 'B1', 'B2', 'B3', 'A1', 'A2'))
        rep.add('PASS' if ok else 'FAIL', 'Mo hinh khong chon dac trung dung ca 21 bien')
        okk = all(len(fs['A3-%d' % k]) == k and set(fs['A3-%d' % k]) <= set(names) for k in (21, 15, 10, 5))
        rep.add('PASS' if okk else 'FAIL', 'A3-k co dung k bien, thuoc 21 bien goc')
        nested = all(set(fs['A3-%d' % a]) <= set(fs['A3-%d' % b]) for a, b in ((5, 10), (10, 15), (15, 21)))
        rep.add('PASS' if nested else 'WARN', 'Tap A3 long nhau (5 < 10 < 15 < 21)')
        rk = jl(D / 'feature_rankings.json')
        bad = [k for k in (21, 15, 10, 5) if set(rk['A3-%d' % k]['selected_feature_names']) != set(fs['A3-%d' % k])]
        rep.add('PASS' if not bad else 'FAIL', 'feature_rankings.selected == feature_sets', ', '.join(map(str, bad)))
        topk = [k for k in (21, 15, 10, 5) if set(rk['A3-%d' % k]['ranked_feature_names'][:k]) != set(fs['A3-%d' % k])]
        rep.add('PASS' if not topk else 'WARN', 'Tap chon = top-k theo diem xep hang', ', '.join(map(str, topk)))
        cnt = {m: len(fs[m]) for m in CANDS}
        rep.add('PASS' if cnt == FEATS and sel.get('feature_counts') == FEATS else 'FAIL', 'So bien cac ung vien FINAL khop quy dinh')
        fcv = pd.read_csv(D / 'feature_selection_cv.csv')
        rec = jl(D / 'feature_selection_folds.json')['records']
        okc = (len(fcv) == 12 and set(fcv['model']) == {'A3-21', 'A3-15', 'A3-10', 'A3-5'} and
               np.isfinite(fcv['average_precision']).all() and len(rec) == 12)
        rep.add('PASS' if okc else 'FAIL', 'feature_selection_cv: 4 k x 3 fold, AP huu han')
        fv = ctx.get('fold_val')
        if fv is not None:
            badh = [(r['model'], r['fold']) for r in rec if r['validation_source_indices_sha256'] != sha_arr(fv[r['fold']])]
            rep.add('PASS' if not badh else 'FAIL', 'Hash val-fold trong feature_selection_folds khop cv_fold_indices', str(badh[:3]))
        bap = [(r['model'], r['fold']) for r in rec
               if not (fcv[(fcv['model'] == r['model']) & (fcv['fold'] == r['fold'])]['average_precision'].round(12) == round(r['average_precision'], 12)).all()]
        rep.add('PASS' if not bap else 'FAIL', 'AP theo fold khop giua csv va json', str(bap[:3]))
        return True

    # ---- 8. FINAL / REDUCED -----------------------------------------------------------------------------
    @guard(rep, 'FINAL/REDUCED')
    def _final():
        ap = ctx['ap']
        order = list(CANDS)
        final = min(order, key=lambda k: (-ap[k], FEATS[k], order.index(k)))
        rep.add('PASS' if sel.get('final_model') == final == man.get('final_model') else 'FAIL',
                'FINAL = AP validation cao nhat, hoa -> it bien hon -> thu tu B1,B2,B3,A2,A3-15,A3-10,A3-5',
                'tinh lai=%s, ghi=%s' % (final, sel.get('final_model')))
        rep.add('PASS' if sel.get('candidate_order') == order else 'FAIL', 'Thu tu ung vien FINAL dung quy dinh')

        def reduced(tol):
            el = [k for k in (15, 10, 5) if ap['A2'] - ap['A3-%d' % k] <= 0.01 + tol]
            return 'A3-%d' % min(el) if el else 'A2'
        red, red0 = reduced(1e-12), reduced(0.0)
        rep.add('PASS' if sel.get('reduced_model') == red == man.get('reduced_model') else 'FAIL',
                'REDUCED = k nho nhat co AP(A2) - AP(k) <= 0.01 + 1e-12, khong co -> A2',
                'tinh lai=%s, ghi=%s' % (red, sel.get('reduced_model')))
        if red != red0:
            rep.add('WARN', 'DUNG SAI 1e-12 THAY DOI KET QUA REDUCED', 'voi dung sai: %s; khong dung sai: %s -> nhom phai quyet dinh' % (red, red0))
        else:
            rep.add('INFO', 'Dung sai 1e-12 khong anh huong REDUCED', 'REDUCED=%s' % red)
        gaps = ', '.join('k%d: %.6f' % (k, ap['A2'] - ap['A3-%d' % k]) for k in (15, 10, 5))
        rep.add('INFO', 'Chenh AP(A2) - AP(A3-k) (nguong 0.01)', gaps)
        rep.add('PASS' if abs(sel.get('final_threshold', -1) - ctx['thr'][final]) < 1e-12 else 'FAIL', 'final_threshold == nguong F2 cua FINAL')
        pairs = [p.get('id') for p in sel.get('bootstrap_pairs', [])]
        rep.add('PASS' if pairs == list(PAIRS) else 'FAIL', '5 cap bootstrap du kien dung ten va thu tu', ', '.join(map(str, pairs)))
        if final == 'B3':
            rep.add('WARN', 'FINAL = B3: cap FINAL_minus_B3 se bang 0 (tu so sanh); can ghi ro trong bao cao')
        if red == 'A2':
            rep.add('INFO', 'REDUCED = A2: cap REDUCED_minus_A2 se bang 0')
        spread = max(ap[k] for k in CANDS) - min(ap[k] for k in CANDS if k != 'B1')
        rep.add('INFO', 'Do rong AP giua cac ung vien (tru B1)', '%.4f -> neu nho, CI bootstrap se chua 0; khong khang dinh cai tien' % spread)
        return True

    # ---- 9. moi truong, phe duyet, protocol ---------------------------------------------------------------
    @guard(rep, 'Moi truong')
    def _env():
        env = jl(D / 'environment.json')
        pk = env.get('packages', {})
        rep.add('PASS' if len(pk) == 48 else 'FAIL', 'environment.json co 48 goi', 'co %d' % len(pk))
        rep.add('PASS' if env.get('python') == '3.13.18' else ('FAIL' if official else 'WARN'), 'Python = 3.13.18', str(env.get('python')))
        vt = {}
        for line in (D / 'versions.txt').read_text(encoding='utf-8').splitlines():
            if '==' in line:
                a, b = line.split('==', 1)
                vt[a] = b
        rep.add('PASS' if vt == pk else 'FAIL', 'versions.txt == environment.json.packages')
        rep.add('PASS' if man.get('environment') == env else 'FAIL', 'manifest.environment == environment.json')
        ls = sha_file(D / 'requirements-lock.txt')
        rep.add('PASS' if ls == env.get('lock_sha256') == (CANON_LOCK if official else ls) else 'FAIL',
                'SHA requirements-lock.txt == lock da kiem toan', ls[:12])
        lp = parse_lock(D / 'requirements-lock.txt')
        pk_n = {norm(k): v for k, v in pk.items()}
        diff = sorted(k for k in set(lp) | set(pk_n) if lp.get(k) != pk_n.get(k))
        rep.add('PASS' if not diff else 'FAIL', 'Goi da cai khop tung phien ban trong requirements-lock.txt', ', '.join(diff[:6]))
        if lock:
            rep.add('PASS' if sha_file(lock) == ls else 'FAIL', 'requirements-lock.txt trong ket qua == --lock cua nhom')
        for k in ('numpy', 'scikit-learn', 'xgboost', 'scipy', 'pandas'):
            rep.add('INFO', 'Phien ban ' + k, str(pk_n.get(k)))
        return True

    @guard(rep, 'Phe duyet')
    def _appr():
        a = man.get('approval', {})
        full = all(isinstance(a.get(k), str) and a[k].strip() for k in ('approver', 'approved_at', 'reference', 'authorization_sha256'))
        rep.add('PASS' if full else 'FAIL', 'Manifest ghi day du approver, approved_at, reference, authorization_sha256',
                '%s / %s' % (a.get('approver'), a.get('reference')))
        try:
            t_ap = datetime.fromisoformat(a['approved_at'])
            t_st = datetime.fromisoformat(man['started_at_utc'])
            t_en = datetime.fromisoformat(man['completed_at_utc'])
            rep.add('PASS' if t_ap.tzinfo is not None else 'FAIL', 'approved_at co mui gio')
            rep.add('PASS' if t_ap <= t_st <= t_en else 'FAIL', 'Phe duyet truoc luc bat dau chay; chay xong sau luc bat dau',
                    '%s -> %s -> %s' % (a['approved_at'], man['started_at_utc'], man['completed_at_utc']))
            rep.add('INFO', 'Thoi gian chay', '%.2f gio; max_rss=%s' % (man.get('duration_seconds', 0) / 3600, man.get('resource_evidence', {}).get('max_rss_platform_units')))
        except Exception as e:  # noqa: BLE001
            rep.add('FAIL', 'Doc moc thoi gian phe duyet/chay', str(e))
        if author:
            rep.add('PASS' if a.get('approver', '').strip().lower() != author.strip().lower() else 'FAIL',
                    'Nguoi duyet khac tac gia code', '%s vs %s' % (a.get('approver'), author))
        else:
            rep.add('WARN', 'Chua co --author: khong kiem duoc nguoi duyet khac tac gia')
        if approval:
            ap_j = jl(approval)
            subj = ap_j.get('subject', {})
            want = {'scope': SCOPE, 'source': man.get('source_identity'), 'dataset_sha256': man.get('dataset_sha256'),
                    'split_sha256': man.get('split_sha256'), 'environment_lock_sha256': man.get('environment', {}).get('lock_sha256')}
            ok = all(subj.get(k) == v for k, v in want.items())
            rep.add('PASS' if sha_file(approval) == a.get('authorization_sha256') else 'FAIL', 'SHA file approval == manifest.authorization_sha256')
            rep.add('PASS' if ap_j.get('status') == 'APPROVED' and ap_j.get('decisions_approved') is True else 'FAIL', 'Approval: APPROVED va decisions_approved')
            rep.add('PASS' if ok else 'FAIL', 'Subject trong approval khop source/du lieu/split/lock da chay')
        else:
            rep.add('SKIP', 'Doi chieu file approval (can --approval)')
        return True

    @guard(rep, 'Protocol')
    def _proto():
        rc = jl(D / 'runtime_config.json')
        base = all(rc.get(k) == v for k, v in (('seed', 42), ('cv_folds', 3), ('scope', SCOPE), ('reduced_tolerance_ap', 0.01),
                                               ('reduced_numeric_tolerance', 1e-12), ('reduced_fallback', 'A2'),
                                               ('a3_21_role', 'diagnostic_only'), ('final_tie', list(CANDS))))
        rep.add('PASS' if base else 'FAIL', 'runtime_config: seed 42, 3-fold, dung sai REDUCED, thu tu FINAL')
        rep.add('PASS' if rc.get('weighting') == 'per_fit_scale_pos_weight_N0_over_N1' else 'FAIL', 'A1 dung scale_pos_weight = N0/N1 theo tung lan fit')
        if protocol:
            pj = jl(protocol)
            rep.add('PASS' if pj == rc else 'FAIL', 'runtime_config == protocol_v4.json cua nhom')
            rep.add('PASS' if lk.get('subject', {}).get('protocol_sha256') == sha_file(protocol) else 'FAIL', 'SHA protocol trong lock == --protocol')
        if rc.get('reduced_numeric_tolerance_requires_explicit_team_confirmation'):
            rep.add('WARN', 'Dung sai REDUCED 1e-12 dang cho nhom xac nhan ro rang')
        log = (D / 'execution.log').read_text(encoding='utf-8')
        rep.add('PASS' if 'DEV finished' in log and 'no held-out' in log else 'FAIL', 'execution.log: ket thuc, khong cham held-out')
        return True

    return rep


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dev-dir', required=True)
    ap.add_argument('--data')
    ap.add_argument('--ref-split-npz')
    ap.add_argument('--protocol')
    ap.add_argument('--lock')
    ap.add_argument('--approval')
    ap.add_argument('--author')
    ap.add_argument('--manifest-sha')
    ap.add_argument('--official', action='store_true')
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    rep = verify(a.dev_dir, a.data, a.ref_split_npz, a.protocol, a.lock, a.approval, a.author, a.manifest_sha, a.official)
    summary = {s: rep.count(s) for s in ('PASS', 'WARN', 'FAIL', 'INFO', 'SKIP')}
    print('\nTONG KET: ' + ', '.join('%d %s' % (v, k) for k, v in summary.items()))
    if a.report:
        Path(a.report).write_text(json.dumps(dict(summary=summary, checks=rep.rows), indent=2, ensure_ascii=False), encoding='utf-8')
    return 1 if summary['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())