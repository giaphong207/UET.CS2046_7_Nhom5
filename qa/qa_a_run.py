#!/usr/bin/env python3
"""qa_a_run.py (v0.1) - D3/D6: kiem tra DOC LAP dau ra A4/A5 cua A.

Script KHONG import code cua A, B hay C. Chi dung numpy, pandas, scikit-learn.
No doc cac file ket qua (manifest, selection, threshold_search, test_predictions, ...)
va TU TINH LAI nhung gi co the tinh lai, de so voi so A bao cao.

Kiem tra (A4):
  1. manifest: trang thai, seed 42, 3-fold, SHA-256 tung artifact, SHA-256 CSV (neu co --data).
  2. selection_lock: lock_id tinh lai, khoa khong tham chieu file test, khoa truoc luc A4 xong.
  3. split: roi nhau, phu du, dung kich thuoc, SHA archive, trung tung phan tu voi idx tham chieu
     (--ref-idx-dir hoac --ref-split-npz) va voi phep chia chuan (B v9: 0.30 roi 0.50, seed 42).
  4. validation: F1/F2 tinh lai tu tp/fp/fn, AP cua Dummy = ty le duong.
  5. nguong F2: luoi 199 muc, hoa -> nguong nho nhat, khop selection.json.
  6. chon k va FINAL: tu cai dat lai quy tac cua A (V3) va in them ket qua cua quy tac V4.
  7. test: row_index/y_true khop CSV, A1 == A2, FINAL == mo hinh da chon, tinh lai
     AP/AUC/F1/F2/ma tran nham lan tu xac suat o nguong da khoa.
Kiem tra (A5, neu co --a5-dir):
  8. paired bootstrap: tu chay lai voi seed 42 va so voi paired_bootstrap_summary.json.
  9. SHAP/LIME: so dong, seed, thuat toan, ca giai thich nam trong test, nen nam trong train.
 10. manifest_a5: lien ket voi manifest A4, hash artifact.
Tuy chon: --ref-val-ap "B1:0.4039,B2:0.4231" so AP validation voi B/C (dung --ap-tol).

Ma thoat: 1 neu co FAIL, 0 neu khong.
Luu y: day la kiem tra tinh toan lai; khong thay the doc ma. Chua duoc thu tren ket qua that
cua A (xem README ben canh).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

CANON_CSV = '19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0'
CANON_NPZ = '26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
SHARED_MODE = 'shared_b_v9_original_rows'
TARGET = 'Diabetes_binary'
SEED = 42
GRID = np.linspace(0.01, 0.99, 199)
FEATURE_COUNTS = (21, 15, 10, 5)
SPLITS = ('train', 'validation', 'test')
CORE_IDS = ['B0', 'B1', 'B2', 'B3', 'A1', 'A2'] + ['A3_k%d' % k for k in FEATURE_COUNTS]
PAIRS = (('B2_minus_B1', 'B2', 'B1'), ('B3_minus_B1', 'B3', 'B1'), ('FINAL_minus_B3', 'FINAL', 'B3'))
NEEDED = ['manifest.json', 'selection.json', 'selection_lock.json', 'split_indices.npz',
          'validation_metrics.csv', 'threshold_search.json', 'test_predictions.csv', 'test_metrics.csv']
METRIC_COLS = ['average_precision', 'roc_auc', 'accuracy', 'precision', 'recall',
               'specificity', 'f1', 'f2']


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, name, detail=''):
        self.rows.append(dict(status=status, check=name, detail=detail))
        print('[%-4s] %s%s' % (status, name, (' - ' + detail) if detail else ''))

    def count(self, status):
        return sum(r['status'] == status for r in self.rows)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def confusion(y, p, t):
    pred = p >= t
    pos = y == 1
    tp = int((pred & pos).sum())
    fp = int((pred & ~pos).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & ~pos).sum())
    return tn, fp, fn, tp


def metrics_from(y, p, t):
    tn, fp, fn, tp = confusion(y, p, t)
    div = lambda a, b: float(a / b) if b else 0.0
    return dict(
        average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
        accuracy=div(tp + tn, tp + tn + fp + fn), precision=div(tp, tp + fp), recall=div(tp, tp + fn),
        specificity=div(tn, tn + fp), f1=div(2 * tp, 2 * tp + fp + fn), f2=div(5 * tp, 5 * tp + 4 * fn + fp),
        tn=tn, fp=fp, fn=fn, tp=tp)


def f2_curve(y, p):
    return np.array([metrics_from_counts_f2(*confusion(y, p, t)) for t in GRID])


def metrics_from_counts_f2(tn, fp, fn, tp):
    d = 5 * tp + 4 * fn + fp
    return 5 * tp / d if d else 0.0


def pick_k(reference_ap, ap_by_k):
    eligible = [k for k in sorted(FEATURE_COUNTS) if reference_ap - ap_by_k[k] <= 0.01 + 1e-12]
    return (min(eligible) if eligible else 21), eligible


def guarded(rep, name, fn):
    try:
        return fn()
    except Exception as exc:  # noqa
        rep.add('FAIL', name, 'loi khi kiem tra: %s: %s' % (type(exc).__name__, exc))
        return None


def verify(a4, a5=None, data=None, ref_idx_dir=None, ref_split_npz=None, ref_val_ap=None,
           ap_tol=0.005, skip_bootstrap=False):
    rep = Report()
    a4 = Path(a4)
    missing = [n for n in NEEDED if not (a4 / n).is_file()]
    if missing:
        rep.add('FAIL', 'Du file A4', 'thieu: ' + ', '.join(missing))
        return rep
    man = load_json(a4 / 'manifest.json')
    sel = load_json(a4 / 'selection.json')
    lock = load_json(a4 / 'selection_lock.json')
    trace = load_json(a4 / 'threshold_search.json')
    research = man.get('status') == 'RESEARCH_TEST_COMPLETE'
    ctx = {}

    def s_manifest():
        rep.add('INFO', 'Trang thai A4', 'status=%s run_id=%s' % (man.get('status'), man.get('run_id')))
        if research:
            rep.add('PASS', 'Lan chay chinh thuc', 'status = RESEARCH_TEST_COMPLETE')
        else:
            rep.add('WARN', 'Khong phai lan chay chinh thuc',
                    'status khac RESEARCH_TEST_COMPLETE: chi la smoke/synthetic, KHONG dung so nay lam ket qua bao cao')
        ok = man.get('manifest_version') == 3 and man.get('seed') == SEED
        rep.add('PASS' if ok else 'FAIL', 'Manifest version 3, seed 42',
                'version=%s seed=%s' % (man.get('manifest_version'), man.get('seed')))
        folds = man.get('cv_folds')
        rep.add('PASS' if folds == 3 else ('FAIL' if research else 'WARN'), 'CV 3-fold', 'cv_folds=%s' % folds)
        bad = []
        for name, digest in man.get('artifact_hashes', {}).items():
            fp = a4 / name
            if not fp.is_file() or sha256_file(fp) != digest:
                bad.append(name)
        rep.add('PASS' if not bad and man.get('artifact_hashes') else 'FAIL', 'SHA-256 artifact A4',
                ('%d file khop' % len(man.get('artifact_hashes', {}))) if not bad else 'lech/thieu: ' + ', '.join(bad))
        if data:
            digest = sha256_file(data)
            rep.add('PASS' if digest == man.get('dataset_sha256') else 'FAIL',
                    'SHA-256 CSV khop manifest', digest[:16] + '...')
        d = man.get('dataset_sha256')
        if d == CANON_CSV:
            rep.add('PASS', 'CSV la file chuan cua nhom', CANON_CSV[:16] + '...')
        else:
            rep.add('FAIL' if research else 'INFO', 'CSV khac file chuan cua nhom', str(d)[:16] + '...')

    def s_lock():
        body = {k: v for k, v in lock.items() if k != 'lock_id'}
        lid = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        ok = lid == lock.get('lock_id') == man.get('selection_lock_id')
        rep.add('PASS' if ok else 'FAIL', 'selection_lock: lock_id tinh lai khop manifest', lid[:16] + '...')
        bad = [n for n, h in lock.get('artifact_hashes', {}).items()
               if not (a4 / n).is_file() or sha256_file(a4 / n) != h]
        rep.add('PASS' if not bad else 'FAIL', 'selection_lock: artifact truoc test con nguyen ven',
                'lech/thieu: ' + ', '.join(bad) if bad else '%d file' % len(lock.get('artifact_hashes', {})))
        leaked = [n for n in lock.get('artifact_hashes', {}) if n.startswith('test_')]
        rep.add('PASS' if not leaked else 'FAIL', 'Khoa khong tham chieu file test',
                ', '.join(leaked) if leaked else 'chon mo hinh/k/nguong duoc khoa truoc khi co ket qua test')
        try:
            before = datetime.fromisoformat(lock['locked_at_utc']) <= datetime.fromisoformat(man['completed_at_utc'])
            rep.add('PASS' if before else 'FAIL', 'Thoi diem khoa <= thoi diem A4 xong')
        except Exception:
            rep.add('WARN', 'Khong doc duoc thoi diem khoa/hoan tat')

    def s_split():
        with np.load(a4 / 'split_indices.npz', allow_pickle=False) as z:
            splits = {k: z[k] for k in z.files}
        ctx['splits'] = splits
        rep.add('PASS' if set(splits) == set(SPLITS) else 'FAIL', 'Archive split co train/validation/test')
        allx = np.concatenate([splits[k] for k in SPLITS])
        total = man.get('total_rows')
        cover = len(allx) == total and np.array_equal(np.sort(allx), np.arange(total))
        rep.add('PASS' if cover else 'FAIL', 'Split roi nhau va phu du moi dong', '%d dong' % len(allx))
        sizes = {k: int(len(v)) for k, v in splits.items()}
        rep.add('PASS' if sizes == man.get('split_counts') else 'FAIL', 'Kich thuoc split khop manifest', str(sizes))
        digest = sha256_file(a4 / 'split_indices.npz')
        rep.add('PASS' if digest == man.get('split_archive_sha256') else 'FAIL', 'SHA archive split khop manifest')
        if man.get('split_mode') == SHARED_MODE:
            rep.add('PASS' if digest == CANON_NPZ else ('FAIL' if research else 'WARN'),
                    'Archive = kho chuan 26f95eee...', digest[:16] + '...')
        mp = a4 / 'source_row_indices.npy'
        mapping = np.load(mp, allow_pickle=False) if mp.is_file() else np.arange(total)
        ctx['mapping'] = mapping
        if ref_idx_dir:
            for key, name in (('train', 'idx_train.npy'), ('validation', 'idx_val.npy'), ('test', 'idx_test.npy')):
                ref = np.load(Path(ref_idx_dir) / name)
                same = np.array_equal(ref, mapping[splits[key]])
                rep.add('PASS' if same else 'FAIL', 'Split %s trung tung phan tu voi %s' % (key, name))
        if ref_split_npz:
            with np.load(ref_split_npz, allow_pickle=False) as z:
                for key in SPLITS:
                    rep.add('PASS' if np.array_equal(z[key], mapping[splits[key]]) else 'FAIL',
                            'Split %s trung tung phan tu voi %s' % (key, Path(ref_split_npz).name))
        if data:
            y = pd.read_csv(data, usecols=[TARGET])[TARGET].to_numpy()
            ctx['y_all'] = y
            if len(y) != man.get('source_rows'):
                rep.add('FAIL', 'So dong CSV khop manifest', '%d vs %s' % (len(y), man.get('source_rows')))
            if man.get('split_mode') == SHARED_MODE and np.array_equal(mapping, np.arange(len(y))):
                tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=SEED)
                va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
                exp = dict(train=tr, validation=va, test=te)
                for key in SPLITS:
                    rep.add('PASS' if np.array_equal(exp[key], splits[key]) else 'FAIL',
                            'Split %s = phep chia chuan (0.30 roi 0.50, seed 42)' % key)
            else:
                rep.add('INFO', 'Bo qua doi chieu phep chia chuan', 'split_mode=%s (khong phai shared B v9)' % man.get('split_mode'))
            cc = man.get('split_class_counts', {})
            for key in SPLITS:
                pos = int(y[mapping[splits[key]]].sum())
                want = cc.get(key, {}).get('positive_count')
                rep.add('PASS' if pos == want else 'FAIL', 'So mau duong %s khop CSV' % key, '%d vs %s' % (pos, want))

    def s_validation():
        v = pd.read_csv(a4 / 'validation_metrics.csv', float_precision='round_trip')
        ctx['val'] = v
        rep.add('PASS' if list(v['model']) == CORE_IDS else 'FAIL', 'validation_metrics co du 10 mo hinh theo thu tu')
        npos = man.get('split_class_counts', {}).get('validation', {}).get('positive_count')
        nval = man.get('split_counts', {}).get('validation')
        bad = []
        for _, r in v.iterrows():
            tn, fp, fn, tp = (int(r[c]) for c in ('tn', 'fp', 'fn', 'tp'))
            if tn + fp + fn + tp != nval or tp + fn != npos:
                bad.append(r['model'] + ':ma tran')
            if abs(r['f2'] - metrics_from_counts_f2(tn, fp, fn, tp)) > 1e-9:
                bad.append(r['model'] + ':F2')
            d1 = 2 * tp + fp + fn
            if abs(r['f1'] - (2 * tp / d1 if d1 else 0.0)) > 1e-9:
                bad.append(r['model'] + ':F1')
        rep.add('PASS' if not bad else 'FAIL', 'Validation: ma tran nham lan, F1 va F2 tinh lai khop',
                ', '.join(bad) if bad else 'cung Validation n=%s, duong=%s' % (nval, npos))
        b0 = float(v.loc[v.model == 'B0', 'average_precision'].iloc[0])
        if npos and nval:
            rep.add('PASS' if abs(b0 - npos / nval) < 1e-9 else 'FAIL', 'AP cua Dummy B0 = ty le duong validation',
                    '%.6f vs %.6f' % (b0, npos / nval))
        rep.add('INFO', 'AP validation', ', '.join('%s=%.4f' % (m, a) for m, a in zip(v.model, v.average_precision)))

    def s_thresholds():
        flag = []
        for key, row in trace['models'].items():
            vals = np.asarray(row['f2_values'], dtype=float)
            w = int(np.argmax(vals))
            if len(vals) != 199 or w != row['winner_grid_index'] or float(GRID[w]) != row['selected_threshold']:
                flag.append(key)
            if sel['validation_f2_thresholds'].get(key) != float(GRID[w]):
                flag.append(key + ':selection.json')
        rep.add('PASS' if not flag and set(trace['models']) == set(CORE_IDS) else 'FAIL',
                'Nguong F2: luoi 199 muc, hoa -> nguong nho nhat, khop selection.json',
                ', '.join(flag) if flag else '10 mo hinh')
        pol = trace.get('policy', {})
        rep.add('PASS' if pol.get('beta') == 2 and pol.get('tie_rule') == 'smallest_threshold_exact_tie' else 'FAIL',
                'Chinh sach nguong: beta=2, hoa -> nho nhat')
        rep.add('PASS' if np.allclose(pol.get('grid', []), GRID, atol=1e-12, rtol=0) else 'FAIL',
                'Luoi nguong = linspace(0.01, 0.99, 199)')

    def s_selection():
        v = ctx['val']
        ap = dict(zip(v.model, v.average_precision))
        k, eligible = pick_k(ap['A2'], {k: ap['A3_k%d' % k] for k in FEATURE_COUNTS})
        rep.add('PASS' if k == sel.get('selected_feature_k') and eligible == sel.get('eligible_feature_counts') else 'FAIL',
                'Chon k: tinh lai theo quy tac AP giam <= 0.01', 'k=%d, du dieu kien=%s (A ghi k=%s)' % (k, eligible, sel.get('selected_feature_k')))
        cands = ['B1', 'B2', 'B3', 'A2', 'A3_k%d' % k]
        final = max(cands, key=lambda c: ap[c])
        rep.add('PASS' if final == sel.get('final_model') else 'FAIL', 'FINAL: tinh lai theo quy tac V3 (AP validation cao nhat, hoa -> thu tu)',
                'tinh lai=%s, A ghi=%s' % (final, sel.get('final_model')))
        nfeat = {'B1': 21, 'B2': 21, 'B3': 21, 'A2': 21, 'A3_k15': 15, 'A3_k10': 10, 'A3_k5': 5}
        order = ['B1', 'B2', 'B3', 'A2', 'A3_k15', 'A3_k10', 'A3_k5']
        best = max(ap[c] for c in order)
        v4 = min((c for c in order if ap[c] == best), key=lambda c: (nfeat[c], order.index(c)))
        rep.add('INFO', 'Quy tac FINAL cua V4 (tat ca A3, hoa -> it bien hon)',
                'se chon %s (quy tac hien tai cua A chon %s)%s' % (v4, final, '' if v4 == final else '  <-- KHAC NHAU, can chot'))
        rep.add('INFO', 'REDUCED (V4): ' + ('A3_k%d' % k if eligible else 'A2 (khong k<21 dat)'))
        ctx['final'] = sel.get('final_model')

    def s_test():
        pred = pd.read_csv(a4 / 'test_predictions.csv', float_precision='round_trip')
        tm = pd.read_csv(a4 / 'test_metrics.csv', float_precision='round_trip')
        splits, mapping = ctx['splits'], ctx['mapping']
        rows = mapping[splits['test']]
        rep.add('PASS' if np.array_equal(pred['row_index'].to_numpy(), rows) else 'FAIL', 'test_predictions.row_index = vi tri dong cua tap test')
        if 'y_all' in ctx:
            rep.add('PASS' if np.array_equal(pred['y_true'].to_numpy(), ctx['y_all'][rows]) else 'FAIL', 'y_true trong test khop nhan trong CSV')
        pcols = [c for c in pred.columns if c.startswith('prob_')]
        finite = all(np.isfinite(pred[c]).all() and pred[c].between(0, 1).all() for c in pcols)
        rep.add('PASS' if finite else 'FAIL', 'Xac suat test huu han trong [0,1]', '%d cot' % len(pcols))
        rep.add('PASS' if np.array_equal(pred['prob_A1'], pred['prob_A2']) else 'FAIL', 'prob_A1 == prob_A2 (cung mo hinh, A2 chi doi nguong)')
        fm = sel.get('final_model')
        rep.add('PASS' if np.array_equal(pred['prob_FINAL'], pred['prob_' + fm]) else 'FAIL', 'prob_FINAL == prob_%s (mo hinh da khoa)' % fm)
        y = pred['y_true'].to_numpy()
        bad, table = [], []
        for _, r in tm.iterrows():
            m = r['model']
            t = sel['final_threshold'] if m == 'FINAL' else sel['test_thresholds'].get(m)
            if t is None:
                bad.append(m + ':khong co nguong khoa')
                continue
            got = metrics_from(y, pred['prob_' + m].to_numpy(dtype=float), float(t))
            for c in ('tn', 'fp', 'fn', 'tp'):
                if int(r[c]) != got[c]:
                    bad.append('%s:%s' % (m, c))
            for c in METRIC_COLS:
                if c in r and abs(r[c] - got[c]) > 1e-8:
                    bad.append('%s:%s' % (m, c))
            if abs(r['threshold'] - float(t)) > 1e-12:
                bad.append(m + ':nguong')
            table.append('%s thr=%.3f AP=%.4f recall=%.3f prec=%.3f F2=%.3f' % (m, t, got['average_precision'], got['recall'], got['precision'], got['f2']))
        rep.add('PASS' if not bad else 'FAIL', 'test_metrics: tinh lai tu xac suat o nguong da khoa', ', '.join(bad) if bad else '%d dong khop' % len(tm))
        for line in table:
            rep.add('INFO', 'TEST ' + line)
        ref = a4 / 'test_reference_metrics.csv'
        if ref.is_file():
            rm = pd.read_csv(ref, float_precision='round_trip')
            badr = []
            for _, r in rm.iterrows():
                got = metrics_from(y, pred['prob_' + r['model']].to_numpy(dtype=float), 0.5)
                if any(int(r[c]) != got[c] for c in ('tn', 'fp', 'fn', 'tp')) or any(abs(r[c] - got[c]) > 1e-8 for c in METRIC_COLS if c in r):
                    badr.append(r['model'])
            rep.add('PASS' if not badr else 'FAIL', 'test_reference_metrics (nguong 0.5) tinh lai khop', ', '.join(badr))
        ctx['pred'] = pred
        tt = sel.get('test_thresholds', {})
        rep.add('INFO', 'Nguong test', 'B0/B1/B2/B3/A1 o 0.5; chi A2/A3 dung nguong F2 (cong bo ro khi so sanh F2 giua cac mo hinh)' if all(tt.get(k) == 0.5 for k in ('B1', 'B2', 'B3', 'A1')) else str(tt))

    def s_xref():
        v = ctx['val']
        ap = dict(zip(v.model, v.average_precision))
        for item in ref_val_ap.split(','):
            k, val = item.split(':')
            diff = ap[k.strip()] - float(val)
            rep.add('PASS' if abs(diff) <= ap_tol else 'WARN', 'AP validation %s so voi tham chieu' % k.strip(),
                    'A=%.4f tham chieu=%.4f lech=%+.4f (nguong %.4f)' % (ap[k.strip()], float(val), diff, ap_tol))

    guarded(rep, 'Manifest', s_manifest)
    guarded(rep, 'Selection lock', s_lock)
    guarded(rep, 'Split', s_split)
    guarded(rep, 'Validation', s_validation)
    guarded(rep, 'Nguong F2', s_thresholds)
    if 'val' in ctx:
        guarded(rep, 'Chon k/FINAL', s_selection)
    if 'splits' in ctx:
        guarded(rep, 'Test', s_test)
    if ref_val_ap and 'val' in ctx:
        guarded(rep, 'Doi chieu AP', s_xref)
    if a5:
        verify_a5(rep, Path(a5), a4, man, sel, ctx, research, skip_bootstrap)
    return rep


def verify_a5(rep, a5, a4, man, sel, ctx, research, skip_bootstrap):
    if 'pred' not in ctx:
        rep.add('FAIL', 'A5: thieu du lieu test tu A4 de doi chieu')
        return

    def s_boot():
        summ = load_json(a5 / 'paired_bootstrap_summary.json')
        comps = summ['comparisons']
        base = [k for k, _, _ in PAIRS]
        rep.add('PASS' if list(comps) == base else 'WARN', 'Cac cap bootstrap',
                ', '.join(comps) + ('' if list(comps) == base else '  (khac 3 cap goc V3; kiem them cap mo rong neu co cot prob_*)'))
        pairs = [(k,) + tuple(k.split('_minus_')) for k in comps if k.count('_minus_') == 1]
        pred = ctx['pred']
        y = pred['y_true'].to_numpy()
        names = {n for _, l, r in pairs for n in (l, r)}
        missing = sorted(n for n in names if 'prob_' + n not in pred.columns)
        if missing:
            rep.add('WARN', 'Thieu cot prob_* trong test_predictions de chay lai bootstrap', ', '.join(missing))
            pairs = [t for t in pairs if t[1] not in missing and t[2] not in missing]
            names -= set(missing)
        probs = {k: pred['prob_' + k].to_numpy(dtype=float) for k in sorted(names)}
        attempts = {c['n_attempted_bootstrap'] for c in comps.values()}
        rep.add('PASS' if attempts == {1000} else ('FAIL' if research else 'WARN'), 'So lan bootstrap = 1000', str(sorted(attempts)))
        if skip_bootstrap or len(attempts) != 1:
            rep.add('SKIP', 'Chay lai bootstrap doc lap')
            return
        n_boot = attempts.pop()
        rng = np.random.default_rng(SEED)
        deltas = {k: [] for k, _, _ in pairs}
        excluded = 0
        unique, alias = {}, {}
        for k, arr in probs.items():
            for u, uarr in unique.items():
                if np.array_equal(arr, uarr):
                    alias[k] = u
                    break
            else:
                unique[k] = arr
                alias[k] = k
        for i in range(n_boot):
            ix = rng.integers(0, len(y), size=len(y))
            if len(np.unique(y[ix])) < 2:
                excluded += 1
                continue
            aps = {u: average_precision_score(y[ix], arr[ix]) for u, arr in unique.items()}
            for key, left, right in pairs:
                deltas[key].append(aps[alias[left]] - aps[alias[right]])
        bad = []
        for key, left, right in pairs:
            if key not in comps:
                bad.append(key + ':thieu')
                continue
            c = comps[key]
            d = np.asarray(deltas[key])
            point = float(average_precision_score(y, probs[left]) - average_precision_score(y, probs[right]))
            lo, hi = np.quantile(d, [0.025, 0.975], method='linear')
            if (abs(c['delta_ap_point'] - point) > 1e-9 or abs(c['ci95_low'] - lo) > 1e-9 or abs(c['ci95_high'] - hi) > 1e-9
                    or c['n_valid_bootstrap'] != len(d) or c['n_excluded_bootstrap'] != excluded):
                bad.append(key)
            rep.add('INFO', 'Bootstrap ' + key, 'dAP=%+.4f CI95 [%+.4f, %+.4f]%s' % (
                point, lo, hi, '  (CI chua 0)' if lo <= 0 <= hi else ''))
        rep.add('PASS' if not bad else 'FAIL', 'Bootstrap tu chay lai (seed 42) khop paired_bootstrap_summary.json',
                ', '.join(bad) if bad else '%d lan, %d loai' % (n_boot, excluded))
        if sel.get('final_model') == 'B3':
            rep.add('WARN', 'FINAL = B3', 'FINAL_minus_B3 la so sanh mot mo hinh voi chinh no, khong dien giai thanh cai thien')

    def s_xai():
        pred = ctx['pred']
        rows_test = set(pred['row_index'].tolist())
        train_rows = set(ctx['mapping'][ctx['splits']['train']].tolist())
        p = a5 / 'shap_metadata.json'
        if p.is_file():
            m = load_json(p)
            ok = m.get('status') == 'COMPLETED' and m.get('algorithm') == 'permutation' and m.get('random_seed') == SEED
            rep.add('PASS' if ok else 'FAIL', 'SHAP: hoan tat, permutation, seed 42', 'status=%s algorithm=%s' % (m.get('status'), m.get('algorithm')))
            n, b = m.get('explained_rows'), m.get('background_rows')
            want = (n == 500 and b == 100)
            rep.add('PASS' if want else ('FAIL' if research else 'WARN'), 'SHAP: 500 dong giai thich / 100 nen', '%s / %s' % (n, b))
            ex, bg = set(m.get('explained_source_row_indices', [])), set(m.get('background_source_row_indices', []))
            good = ex <= rows_test and bg <= train_rows and not (ex & bg)
            rep.add('PASS' if good else 'FAIL', 'SHAP: dong giai thich thuoc test, nen thuoc train, khong chong')
        else:
            rep.add('SKIP', 'Khong co shap_metadata.json (A5 chay khong co --shap)')
        p = a5 / 'lime_metadata.json'
        if p.is_file():
            m = load_json(p)
            rep.add('PASS' if m.get('num_samples_per_case') == 1000 else ('FAIL' if research else 'WARN'), 'LIME: 1000 mau nhieu moi ca', str(m.get('num_samples_per_case')))
            thr = sel['final_threshold']
            bad = []
            for case, c in m.get('cases', {}).items():
                pos, row = c['test_position'], c['source_row_index']
                if int(pred['row_index'].iloc[pos]) != row:
                    bad.append(case + ':vi tri')
                    continue
                d = c.get('details', {})
                pf = float(pred['prob_FINAL'].iloc[pos])
                if (d.get('truth') != int(pred['y_true'].iloc[pos]) or abs(d.get('probability', -1) - pf) > 1e-8
                        or d.get('prediction') != int(pf >= thr) or abs(d.get('locked_threshold', -1) - thr) > 1e-12):
                    bad.append(case + ':chi tiet')
                kind = (d.get('truth'), d.get('prediction'))
                if {'TP': (1, 1), 'FP': (0, 1), 'FN': (1, 0)}.get(case) != kind:
                    bad.append(case + ':loai ca')
            rep.add('PASS' if not bad else 'FAIL', 'LIME: ca TP/FP/FN khop du doan va nhan that', ', '.join(bad) if bad else ', '.join(m.get('cases', {})))
        else:
            rep.add('SKIP', 'Khong co lime_metadata.json (A5 chay khong co --lime)')

    def s_manifest5():
        m5 = load_json(a5 / 'manifest_a5.json')
        link = (m5.get('source_a4_run_id') == man.get('run_id')
                and m5.get('source_manifest_sha256') == sha256_file(a4 / 'manifest.json')
                and abs(m5.get('locked_threshold', -1) - sel['final_threshold']) < 1e-12)
        rep.add('PASS' if link else 'FAIL', 'manifest_a5 lien ket dung A4 (run_id, SHA manifest, nguong khoa)')
        bad = [n for n, h in m5.get('artifact_hashes', {}).items() if not (a5 / n).is_file() or sha256_file(a5 / n) != h]
        rep.add('PASS' if not bad else 'FAIL', 'SHA-256 artifact A5', 'lech/thieu: ' + ', '.join(bad) if bad else '%d file' % len(m5.get('artifact_hashes', {})))
        rep.add('INFO', 'Trang thai A5', 'status=%s' % m5.get('status'))

    guarded(rep, 'Bootstrap', s_boot)
    guarded(rep, 'SHAP/LIME', s_xai)
    guarded(rep, 'Manifest A5', s_manifest5)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a4-dir', required=True)
    ap.add_argument('--a5-dir')
    ap.add_argument('--data', help='CSV goc (de kiem SHA, nhan, phep chia chuan)')
    ap.add_argument('--ref-idx-dir', help='thu muc co idx_train.npy, idx_val.npy, idx_test.npy (B v15)')
    ap.add_argument('--ref-split-npz', help='kho split tham chieu (shared_split_indices.npz)')
    ap.add_argument('--ref-val-ap', help='vd "B1:0.4039,B2:0.4231,B3:0.4258"')
    ap.add_argument('--ap-tol', type=float, default=0.005)
    ap.add_argument('--skip-bootstrap', action='store_true')
    ap.add_argument('--report', help='ghi bao cao JSON')
    a = ap.parse_args(argv)
    rep = verify(a.a4_dir, a.a5_dir, a.data, a.ref_idx_dir, a.ref_split_npz, a.ref_val_ap, a.ap_tol, a.skip_bootstrap)
    summary = {s: rep.count(s) for s in ('PASS', 'WARN', 'FAIL', 'INFO', 'SKIP')}
    print('\nTONG KET: ' + ', '.join('%d %s' % (v, k) for k, v in summary.items()))
    if a.report:
        Path(a.report).write_text(json.dumps(dict(summary=summary, checks=rep.rows), indent=2, ensure_ascii=False), encoding='utf-8')
    return 1 if summary['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())