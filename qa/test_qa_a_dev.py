"""Test cho qa_a_dev.py tren artifact DEV V4 TONG HOP (khong can xgboost). Chay: python -m pytest -q test_qa_a_dev.py"""
import copy
import hashlib
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split

import qa_a_dev as Q

FEATURES = ['f%02d' % i for i in range(21)]


def sha(path):
    return Q.sha_file(path)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True), encoding='utf-8')


def rehash(d):
    d = Path(d)
    lk = json.loads((d / 'selection_lock.json').read_text())
    lk['selection'] = json.loads((d / 'selection.json').read_text())
    lk['artifacts'] = {n: sha(d / n) for n in lk['artifacts'] if (d / n).is_file()}
    dump(d / 'selection_lock.json', lk)
    names = sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in ('manifest.json', 'artifact_inventory.json'))
    inv = {n: sha(d / n) for n in names}
    dump(d / 'artifact_inventory.json', inv)
    man = json.loads((d / 'manifest.json').read_text())
    man['artifact_sha256'] = inv
    man['artifact_inventory_sha256'] = sha(d / 'artifact_inventory.json')
    man['selection_lock_sha256'] = sha(d / 'selection_lock.json')
    dump(d / 'manifest.json', man)


def build(tmp, n=3000, seed=7):
    tmp = Path(tmp)
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.14).astype(int)
    csv = tmp / 'data.csv'
    pd.DataFrame({'Diabetes_binary': y, 'x': r.random(n)}).to_csv(csv, index=False)
    idx = np.arange(n)
    rem, te = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)
    va, tr = train_test_split(rem, test_size=0.5, random_state=42, stratify=y[rem])
    # dat ten theo B: 0.30 -> test+val, 0.5 -> val/test
    tr, rem = train_test_split(idx, test_size=0.30, random_state=42, stratify=y)
    va, te = train_test_split(rem, test_size=0.5, random_state=42, stratify=y[rem])
    sp = {'train': np.asarray(tr, dtype=np.int64), 'validation': np.asarray(va, dtype=np.int64), 'test': np.asarray(te, dtype=np.int64)}
    np.savez_compressed(tmp / 'ref_split.npz', **sp)
    d = tmp / 'dev'
    d.mkdir()
    np.savez_compressed(d / 'split_indices.npz', **sp)
    yv = y[sp['validation']]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(np.zeros(len(tr)), y[sp['train']]))
    fz, hs = {}, {}
    for i, (a, b) in enumerate(folds):
        fz['fold_%d_train' % i], fz['fold_%d_validation' % i] = sp['train'][a], sp['train'][b]
    for k, v in fz.items():
        hs[k] = Q.sha_arr(v)
    np.savez_compressed(d / 'cv_fold_indices.npz', **fz)
    rows, win = [], {}
    for fam, grid in Q.GRIDS.items():
        best = None
        for i, prm in enumerate(grid):
            f = r.uniform(0.38, 0.45, 3)
            rows.append({'model': fam, 'configuration_id': '%s-%02d' % (fam, i), 'parameters': json.dumps(prm, sort_keys=True),
                         'mean_cv_ap': float(f.mean()), 'std_cv_ap': float(f.std()),
                         **{'fold_%d_ap' % j: float(f[j]) for j in range(3)}, **{'fold_%d_fit_seconds' % j: 1.0 for j in range(3)}})
            if best is None or f.mean() > best[0]:
                best = (float(f.mean()), '%s-%02d' % (fam, i), prm)
        win[fam] = {'configuration_id': best[1], 'params': best[2], 'refit_seconds': 1.0}
    pd.DataFrame(rows).to_csv(d / 'cv_results.csv', index=False)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    base = 1.6 * yv + r.normal(0, 1, len(yv))
    P = {'B0': np.full(len(yv), yv.mean()), 'B1': sig(base - 2.4 + r.normal(0, .3, len(yv))),
         'B2': sig(base - 2.2 + r.normal(0, .3, len(yv))), 'B3': sig(base - 2.1 + r.normal(0, .2, len(yv)))}
    P['A1'] = sig(base - 1.0 + r.normal(0, .2, len(yv)))
    P['A2'] = P['A1'].copy()
    for k in (21, 15, 10, 5):
        P['A3-%d' % k] = sig(base - 1.0 + r.normal(0, .25 + (21 - k) * .004, len(yv)))
    np.savez_compressed(d / 'validation_predictions.npz', row_index=sp['validation'], y_true=yv, **P)
    ap = {m: float(Q.average_precision_score(yv, P[m])) for m in Q.MODELS}
    thr, curves, rowsm, rowsr = {}, {}, [], []
    for m in Q.MODELS:
        c = Q.f2_curve(yv, P[m])
        ix = int(np.argmax(c))
        thr[m] = float(Q.GRID[ix])
        curves[m] = {'grid': Q.GRID.tolist(), 'f2_values': c.tolist(), 'winner_grid_index': ix, 'threshold': thr[m]}
        rowsm.append({'model': m, 'split': 'validation', 'threshold': 0.5 if m == 'A1' else thr[m], **Q.metrics(yv, P[m], 0.5 if m == 'A1' else thr[m])})
        rowsr.append({'model': m, 'split': 'validation', 'threshold': 0.5, **Q.metrics(yv, P[m], 0.5)})
    dump(d / 'threshold_search.json', curves)
    pd.DataFrame(rowsm).to_csv(d / 'validation_metrics.csv', index=False)
    pd.DataFrame(rowsr).to_csv(d / 'validation_reference_metrics.csv', index=False)
    fs = {m: list(FEATURES) for m in ('B0', 'B1', 'B2', 'B3', 'A1', 'A2')}
    rk, frecs, fcv = {}, [], []
    for k in (21, 15, 10, 5):
        fs['A3-%d' % k] = FEATURES[:k]
        rk['A3-%d' % k] = {'ranked_feature_names': list(FEATURES), 'selected_feature_names': FEATURES[:k]}
        for i in range(3):
            apf = float(r.uniform(.38, .44))
            frecs.append({'model': 'A3-%d' % k, 'fold': i, 'average_precision': apf, 'fit_seconds': 1.0,
                          'validation_source_indices_sha256': Q.sha_arr(fz['fold_%d_validation' % i])})
            fcv.append({'model': 'A3-%d' % k, 'fold': i, 'average_precision': apf, 'fit_seconds': 1.0})
    dump(d / 'feature_sets.json', fs)
    dump(d / 'feature_rankings.json', rk)
    dump(d / 'feature_selection_folds.json', {'records': frecs, 'note': 'x'})
    pd.DataFrame(fcv).to_csv(d / 'feature_selection_cv.csv', index=False)
    order = list(Q.CANDS)
    final = min(order, key=lambda k: (-ap[k], Q.FEATS[k], order.index(k)))
    el = [k for k in (15, 10, 5) if ap['A2'] - ap['A3-%d' % k] <= 0.01 + 1e-12]
    red = 'A3-%d' % min(el) if el else 'A2'
    sel = {'final_model': final, 'reduced_model': red, 'final_threshold': thr[final], 'thresholds': thr, 'validation_ap': ap,
           'candidate_order': order, 'a3_21_role': 'diagnostic_only', 'feature_counts': Q.FEATS,
           'bootstrap_pairs': [{'id': p, 'left': 'x', 'right': 'y'} for p in Q.PAIRS], 'selected_configs': win}
    dump(d / 'selection.json', sel)
    pk = {'pkg%02d' % i: '1.0.%d' % i for i in range(48)}
    (d / 'requirements-lock.txt').write_text('\n'.join('%s==%s --hash=sha256:%s' % (k, v, 'ab' * 32) for k, v in pk.items()) + '\n')
    env = {'python': '3.13.18', 'platform': 'Linux', 'packages': pk, 'lock_sha256': sha(d / 'requirements-lock.txt')}
    dump(d / 'environment.json', env)
    (d / 'versions.txt').write_text('\n'.join('%s==%s' % kv for kv in pk.items()) + '\n')
    rc = {'protocol': 'A4_V4_DEV_1', 'scope': Q.SCOPE, 'seed': 42, 'cv_folds': 3, 'reduced_tolerance_ap': 0.01,
          'reduced_numeric_tolerance': 1e-12, 'reduced_fallback': 'A2', 'a3_21_role': 'diagnostic_only', 'final_tie': order,
          'weighting': 'per_fit_scale_pos_weight_N0_over_N1', 'reduced_numeric_tolerance_requires_explicit_team_confirmation': True}
    dump(d / 'runtime_config.json', rc)
    dump(tmp / 'protocol_v4.json', rc)
    dump(d / 'dataset_audit.json', {'rows': n, 'positive_count': int(y.sum())})
    (d / 'fitted_models.joblib').write_bytes(b'not-a-real-pickle')
    (d / 'execution.log').write_text('t DEV started; no held-out scoring permitted\n')
    source = {'files': {'a.py': 'aa'}, 'sha256': 'bb'}
    subject = {'scope': Q.SCOPE, 'protocol_sha256': sha(tmp / 'protocol_v4.json'), 'source': source,
               'environment_lock_sha256': env['lock_sha256'], 'dataset_sha256': sha(csv), 'split_sha256': sha(d / 'split_indices.npz')}
    dump(d / 'selection_lock.json', {'scope': Q.SCOPE, 'subject': subject, 'selection': sel,
                                      'artifacts': {p.name: sha(p) for p in sorted(d.iterdir()) if p.is_file() and p.name != 'execution.log'}})
    (d / 'execution.log').write_text('t DEV started; no held-out scoring permitted\nt DEV finished, 1.0 seconds; no held-out prediction or evaluation\n')
    (d / 'README.md').write_text('A4 V4 DEV train/validation only.\n')
    approval = {'status': 'APPROVED', 'approver': 'Khanh QA', 'approved_at': '2026-11-30T10:00:00+07:00',
                'reference': 'bien-ban-30-11', 'decisions_approved': True, 'subject': subject}
    dump(tmp / 'approval.json', approval)
    inv = {p.name: sha(p) for p in sorted(d.iterdir()) if p.is_file()}
    dump(d / 'artifact_inventory.json', inv)
    man = {'schema': 'A4_V4_DEV_MANIFEST_1', 'scope': Q.SCOPE, 'protocol_version': 'A4_V4_DEV_1',
           'started_at_utc': '2026-11-30T04:00:00+00:00', 'completed_at_utc': '2026-11-30T05:00:00+00:00', 'duration_seconds': 3600.0,
           'resource_evidence': {'max_rss_platform_units': 1}, 'source_identity': source, 'dataset_sha256': sha(csv),
           'split_sha256': sha(d / 'split_indices.npz'), 'cv_fold_indices_sha256': hs, 'environment': env,
           'model_configurations': {}, 'final_model': final, 'reduced_model': red, 'thresholds': thr, 'validation_ap': ap,
           'approval': {'approver': 'Khanh QA', 'reference': 'bien-ban-30-11', 'approved_at': '2026-11-30T10:00:00+07:00',
                        'authorization_sha256': sha(tmp / 'approval.json')},
           'artifact_sha256': inv, 'artifact_inventory_sha256': sha(d / 'artifact_inventory.json'),
           'selection_lock_sha256': sha(d / 'selection_lock.json'), 'held_out_prediction_performed': False,
           'held_out_evaluation_performed': False, 'test_derived_selection_performed': False, 'official_a4_a5_test_complete': False}
    dump(d / 'manifest.json', man)
    return tmp


@pytest.fixture()
def env(tmp_path):
    return build(tmp_path)


def run(tmp, **kw):
    a = dict(data=str(tmp / 'data.csv'), ref_npz=str(tmp / 'ref_split.npz'), protocol=str(tmp / 'protocol_v4.json'),
             approval=str(tmp / 'approval.json'), author='Hung A')
    a.update(kw)
    return Q.verify(str(tmp / 'dev'), **a)


def failed(rep):
    return [r['check'] for r in rep.rows if r['status'] == 'FAIL']


def edit_json(path, fn):
    j = json.loads(Path(path).read_text())
    fn(j)
    dump(path, j)


def test_clean_run_no_fail(env):
    rep = run(env)
    assert failed(rep) == [], failed(rep)
    assert rep.count('PASS') > 60


def test_manifest_sha_warn_then_check(env):
    assert any(r['status'] == 'WARN' and 'manifest-sha' in r['check'] for r in run(env).rows)
    good = sha(env / 'dev' / 'manifest.json')
    assert failed(run(env, manifest_sha=good)) == []
    assert any('manifest SHA' in c for c in failed(run(env, manifest_sha='0' * 64)))


def test_tamper_without_rehash_fails_integrity(env):
    (env / 'dev' / 'README.md').write_text('sua tay')
    assert any('SHA-256 tung file' in c for c in failed(run(env)))


def test_wrong_final_detected_even_after_rehash(env):
    edit_json(env / 'dev' / 'selection.json', lambda j: j.update(final_model='A3-5' if j['final_model'] != 'A3-5' else 'B1'))
    rehash(env / 'dev')
    assert any('FINAL =' in c for c in failed(run(env)))


def test_wrong_reduced_detected(env):
    edit_json(env / 'dev' / 'selection.json', lambda j: j.update(reduced_model='A3-5' if j['reduced_model'] != 'A3-5' else 'A2'))
    rehash(env / 'dev')
    assert any('REDUCED' in c for c in failed(run(env)))


def test_threshold_tamper(env):
    edit_json(env / 'dev' / 'selection.json', lambda j: j['thresholds'].update(B2=j['thresholds']['B2'] + 0.01))
    rehash(env / 'dev')
    assert any('Nguong F2' in c for c in failed(run(env)))


def test_metric_tamper_after_rehash(env):
    p = env / 'dev' / 'validation_metrics.csv'
    t = pd.read_csv(p)
    t.loc[t['model'] == 'B3', 'tp'] += 5
    t.to_csv(p, index=False)
    rehash(env / 'dev')
    assert any('validation_metrics.csv' in c for c in failed(run(env)))


def test_cv_mean_tamper(env):
    p = env / 'dev' / 'cv_results.csv'
    t = pd.read_csv(p)
    t.loc[3, 'mean_cv_ap'] += 0.02
    t.to_csv(p, index=False)
    rehash(env / 'dev')
    assert any('mean/std' in c for c in failed(run(env)))


def test_wrong_winner_config(env):
    def f(j):
        j['selected_configs']['B3']['configuration_id'] = 'B3-00' if j['selected_configs']['B3']['configuration_id'] != 'B3-00' else 'B3-01'
    edit_json(env / 'dev' / 'selection.json', f)
    rehash(env / 'dev')
    assert any('Cau hinh thang' in c for c in failed(run(env)))


def test_grid_param_tamper(env):
    p = env / 'dev' / 'cv_results.csv'
    t = pd.read_csv(p)
    t.loc[0, 'parameters'] = json.dumps({'C': 5.0})
    t.to_csv(p, index=False)
    rehash(env / 'dev')
    assert any('Tham so' in c for c in failed(run(env)))


def test_fold_tamper(env):
    p = env / 'dev' / 'cv_fold_indices.npz'
    z = dict(np.load(p))
    a, b = z['fold_0_validation'].copy(), z['fold_1_validation'].copy()
    z['fold_0_validation'], z['fold_1_validation'] = b, a
    np.savez_compressed(p, **z)
    rehash(env / 'dev')
    assert any('Fold' in c for c in failed(run(env)))


def test_test_file_and_flags(env):
    (env / 'dev' / 'test_predictions.npz').write_bytes(b'x')
    rehash(env / 'dev')
    assert any('test' in c.lower() for c in failed(run(env)))


def test_heldout_flag_true(env):
    edit_json(env / 'dev' / 'manifest.json', lambda j: j.update(held_out_prediction_performed=True))
    assert any('khong cham test' in c for c in failed(run(env)))


def test_a1_a2_alias_broken(env):
    p = env / 'dev' / 'validation_predictions.npz'
    z = dict(np.load(p))
    z['A2'] = np.clip(z['A2'] + 1e-6, 0, 1)
    np.savez_compressed(p, **z)
    rehash(env / 'dev')
    assert any('A2 dung chung' in c for c in failed(run(env)))


def test_row_index_and_labels(env):
    p = env / 'dev' / 'validation_predictions.npz'
    z = dict(np.load(p))
    z['y_true'] = 1 - z['y_true']
    np.savez_compressed(p, **z)
    rehash(env / 'dev')
    assert any('y_true' in c for c in failed(run(env)))
    z['row_index'] = z['row_index'][::-1].copy()
    np.savez_compressed(p, **z)
    rehash(env / 'dev')
    assert any('row_index' in c for c in failed(run(env)))


def test_split_vs_reference(env):
    other = env / 'other.npz'
    z = dict(np.load(env / 'ref_split.npz'))
    z['train'], z['test'] = z['test'], z['train']
    np.savez_compressed(other, **z)
    assert any('kho tham chieu' in c for c in failed(run(env, ref_npz=str(other))))


def test_environment_tamper(env):
    (env / 'dev' / 'versions.txt').write_text('pkg00==9.9.9\n')
    rehash(env / 'dev')
    assert any('versions.txt' in c for c in failed(run(env)))


def test_lock_package_mismatch(env):
    p = env / 'dev' / 'requirements-lock.txt'
    p.write_text(p.read_text().replace('pkg05==1.0.5', 'pkg05==2.0.5'))
    rehash(env / 'dev')
    assert any('requirements-lock' in c for c in failed(run(env)))


def test_approver_equals_author_and_late_approval(env):
    assert any('khac tac gia' in c for c in failed(run(env, author='khanh qa')))
    edit_json(env / 'dev' / 'manifest.json', lambda j: j['approval'].update(approved_at='2026-12-01T10:00:00+07:00'))
    assert any('Phe duyet truoc' in c for c in failed(run(env)))


def test_approval_file_subject_mismatch(env):
    edit_json(env / 'approval.json', lambda j: j['subject'].update(dataset_sha256='0' * 64))
    f = failed(run(env))
    assert any('SHA file approval' in c or 'Subject trong approval' in c for c in f)


def test_missing_file(env):
    (env / 'dev' / 'threshold_search.json').unlink()
    assert any('23 file' in c for c in failed(run(env)))


def test_official_requires_canonical(env):
    f = failed(run(env, official=True))
    assert any('CSV la ban chuan' in c for c in f) and any('Archive split' in c for c in f)


def test_cli_exit_codes(env, capsys):
    base = ['--dev-dir', str(env / 'dev'), '--data', str(env / 'data.csv'), '--ref-split-npz', str(env / 'ref_split.npz'),
            '--protocol', str(env / 'protocol_v4.json'), '--approval', str(env / 'approval.json'), '--author', 'Hung A',
            '--report', str(env / 'r.json')]
    assert Q.main(base) == 0
    assert json.loads((env / 'r.json').read_text())['summary']['FAIL'] == 0
    (env / 'dev' / 'README.md').write_text('x')
    assert Q.main(base) == 1
    