"""Test cho qa_a_run.py. Dung du lieu tong hop; khong import code cua A."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import qa_a_run as qa

GRID = np.linspace(0.01, 0.99, 199)
IDS = ['B0', 'B1', 'B2', 'B3', 'A1', 'A2', 'A3_k21', 'A3_k15', 'A3_k10', 'A3_k5']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts(y, p, t):
    pred = p >= t
    return (int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum()),
            int((~pred & (y == 1)).sum()), int((pred & (y == 1)).sum()))


def row(model, split, y, p, t):
    tn, fp, fn, tp = counts(y, p, t)
    f = lambda a, b: a / b if b else 0.0
    return dict(model=model, split=split, average_precision=average_precision_score(y, p),
                roc_auc=roc_auc_score(y, p), accuracy=(tp + tn) / len(y), precision=f(tp, tp + fp),
                recall=f(tp, tp + fn), specificity=f(tn, tn + fp), f1=f(2 * tp, 2 * tp + fp + fn),
                f2=f(5 * tp, 5 * tp + 4 * fn + fp), threshold=t, tn=tn, fp=fp, fn=fn, tp=tp)


def f2_values(y, p):
    out = []
    for t in GRID:
        tn, fp, fn, tp = counts(y, p, t)
        d = 5 * tp + 4 * fn + fp
        out.append(5 * tp / d if d else 0.0)
    return out


def refresh(a4):
    man = json.loads((a4 / 'manifest.json').read_text())
    lock = json.loads((a4 / 'selection_lock.json').read_text())
    lock['artifact_hashes'] = {n: sha(a4 / n) for n in lock['artifact_hashes']}
    lock.pop('lock_id', None)
    lock['lock_id'] = hashlib.sha256(json.dumps(lock, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (a4 / 'selection_lock.json').write_text(json.dumps(lock))
    man['selection_lock_id'] = lock['lock_id']
    man['artifact_hashes'] = {n: sha(a4 / n) for n in man['artifact_hashes']}
    (a4 / 'manifest.json').write_text(json.dumps(man))


def refresh5(a5, a4):
    m = json.loads((a5 / 'manifest_a5.json').read_text())
    m['source_manifest_sha256'] = sha(a4 / 'manifest.json')
    m['artifact_hashes'] = {n: sha(a5 / n) for n in m['artifact_hashes']}
    (a5 / 'manifest_a5.json').write_text(json.dumps(m))


def a_bootstrap(y, scores, pairs, n_boot):
    """Ban sao thuat toan _bootstrap_family cua A (analysis.py) de tao summary mau."""
    rng = np.random.default_rng(42)
    rows = {k: [] for k, _, _ in pairs}
    excluded = 0
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[ix])) < 2:
            excluded += 1
            continue
        aps = {k: average_precision_score(y[ix], v[ix]) for k, v in scores.items()}
        for key, l, r in pairs:
            rows[key].append(aps[l] - aps[r])
    out = {}
    for key, l, r in pairs:
        d = np.asarray(rows[key])
        lo, hi = np.quantile(d, [0.025, 0.975], method='linear')
        out[key] = dict(delta_ap_point=float(average_precision_score(y, scores[l]) - average_precision_score(y, scores[r])),
                        ci95_low=float(lo), ci95_high=float(hi), n_valid_bootstrap=len(d),
                        n_attempted_bootstrap=n_boot, n_excluded_bootstrap=excluded)
    return out


@pytest.fixture(scope='module')
def clean(tmp_path_factory):
    root = tmp_path_factory.mktemp('run')
    rng = np.random.default_rng(0)
    n = 4000
    y_all = (rng.random(n) < 0.14).astype(int)
    pd.DataFrame({'Diabetes_binary': y_all, 'HighBP': rng.integers(0, 2, n)}).to_csv(root / 'data.csv', index=False)
    tr, tmp = train_test_split(np.arange(n), test_size=0.30, stratify=y_all, random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y_all[tmp], random_state=42)
    splits = dict(train=tr, validation=va, test=te)
    a4 = root / 'a4'
    a4.mkdir()
    np.savez_compressed(a4 / 'split_indices.npz', **splits)
    np.save(a4 / 'source_row_indices.npy', np.arange(n))
    strength = dict(B1=0.5, B2=0.6, B3=0.7, A1=0.68, A3_k21=0.68, A3_k15=0.69, A3_k10=0.66, A3_k5=0.5)

    def make(yy, seed):
        r = np.random.default_rng(seed)
        out = {'B0': np.full(len(yy), yy.mean() if False else 0.14)}
        for k, s in strength.items():
            out[k] = np.clip(0.14 + s * 0.35 * (yy - 0.14) + r.normal(0, 0.12, len(yy)), 0, 1)
        out['A2'] = out['A1']
        out['A3_k21'] = out['A1']
        return out

    yv, yt = y_all[va], y_all[te]
    pv, pt = make(yv, 1), make(yt, 2)
    chosen = {k: float(GRID[int(np.argmax(f2_values(yv, pv[k])))]) for k in IDS}
    ap = {k: average_precision_score(yv, pv[k]) for k in IDS}
    kk = min([k for k in (5, 10, 15, 21) if ap['A2'] - ap['A3_k%d' % k] <= 0.01 + 1e-12] or [21])
    eligible = [k for k in (5, 10, 15, 21) if ap['A2'] - ap['A3_k%d' % k] <= 0.01 + 1e-12]
    cands = ['B1', 'B2', 'B3', 'A2', 'A3_k%d' % kk]
    final = max(cands, key=lambda c: ap[c])
    vrows = [row(k, 'validation', yv, pv[k], chosen[k] if (k == 'A2' or k.startswith('A3')) else 0.5) for k in IDS]
    pd.DataFrame(vrows).to_csv(a4 / 'validation_metrics.csv', index=False)
    trace = dict(policy=dict(beta=2, tie_rule='smallest_threshold_exact_tie', grid=GRID.tolist()), models={})
    for k in IDS:
        vals = f2_values(yv, pv[k])
        w = int(np.argmax(vals))
        trace['models'][k] = dict(f2_values=vals, winner_grid_index=w, selected_threshold=float(GRID[w]), max_f2=max(vals))
    (a4 / 'threshold_search.json').write_text(json.dumps(trace))
    test_ids = ['B0', 'B1', 'B2', 'B3', 'A1', 'A2', 'A3_k%d' % kk]
    tthr = {k: (chosen[k] if k in ('A2', 'A3_k%d' % kk) else 0.5) for k in test_ids}
    selection = dict(selected_feature_k=kk, eligible_feature_counts=eligible, final_model=final,
                     final_threshold=chosen[final], validation_f2_thresholds=chosen, test_thresholds=tthr)
    (a4 / 'selection.json').write_text(json.dumps(selection))
    pred = pd.DataFrame(dict(row_index=te, y_true=yt))
    for k in test_ids:
        pred['prob_' + k] = pt[k]
    pred['prob_FINAL'] = pt[final]
    pred.to_csv(a4 / 'test_predictions.csv', index=False)
    trows = [row(k, 'test', yt, pt[k], tthr[k]) for k in test_ids] + [row('FINAL', 'test', yt, pt[final], chosen[final])]
    pd.DataFrame(trows).to_csv(a4 / 'test_metrics.csv', index=False)
    pd.DataFrame([row(k, 'test', yt, pt[k], 0.5) for k in test_ids] + [row('FINAL', 'test', yt, pt[final], 0.5)]
                 ).to_csv(a4 / 'test_reference_metrics.csv', index=False)
    lock_files = ['selection.json', 'validation_metrics.csv', 'threshold_search.json', 'split_indices.npz']
    lock = dict(run_id='a4_test', locked_at_utc='2026-11-29T01:00:00+00:00', artifact_hashes={f: sha(a4 / f) for f in lock_files})
    lock['lock_id'] = hashlib.sha256(json.dumps(lock, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    (a4 / 'selection_lock.json').write_text(json.dumps(lock))
    manifest = dict(run_id='a4_test', status='SYNTHETIC_QA_ONLY', manifest_version=3, seed=42, cv_folds=3,
                    dataset_sha256=sha(root / 'data.csv'), source_rows=n, total_rows=n, split_mode=qa.SHARED_MODE,
                    split_counts={k: len(v) for k, v in splits.items()}, split_archive_sha256=sha(a4 / 'split_indices.npz'),
                    split_class_counts={k: dict(positive_count=int(y_all[v].sum())) for k, v in splits.items()},
                    selection_lock_id=lock['lock_id'], completed_at_utc='2026-11-29T02:00:00+00:00')
    manifest['artifact_hashes'] = {f: sha(a4 / f) for f in lock_files + ['selection_lock.json', 'test_predictions.csv',
                                   'test_metrics.csv', 'test_reference_metrics.csv', 'source_row_indices.npy']}
    (a4 / 'manifest.json').write_text(json.dumps(manifest))
    # A5
    a5 = root / 'a5'
    a5.mkdir()
    scores = {k: pred['prob_' + k].to_numpy() for k in ('B1', 'B2', 'B3', 'FINAL')}
    comps = a_bootstrap(yt, scores, qa.PAIRS, 80)
    (a5 / 'paired_bootstrap_summary.json').write_text(json.dumps(dict(comparisons=comps)))
    tr_rows = tr.tolist()
    (a5 / 'shap_metadata.json').write_text(json.dumps(dict(
        status='COMPLETED', algorithm='permutation', random_seed=42, explained_rows=40, background_rows=20,
        explained_source_row_indices=te[:40].tolist(), background_source_row_indices=tr_rows[:20])))
    fpred = pred['prob_FINAL'].to_numpy()
    cases = {}
    thr = chosen[final]
    for case, (t_, p_) in {'TP': (1, 1), 'FP': (0, 1), 'FN': (1, 0)}.items():
        pos = int(np.flatnonzero((yt == t_) & ((fpred >= thr).astype(int) == p_))[0])
        cases[case] = dict(test_position=pos, source_row_index=int(te[pos]), details=dict(
            truth=t_, probability=float(fpred[pos]), prediction=p_, locked_threshold=thr))
    (a5 / 'lime_metadata.json').write_text(json.dumps(dict(num_samples_per_case=1000, cases=cases)))
    m5 = dict(source_a4_run_id='a4_test', source_manifest_sha256=sha(a4 / 'manifest.json'),
              locked_threshold=thr, status='SYNTHETIC_QA_ONLY')
    m5['artifact_hashes'] = {f: sha(a5 / f) for f in ('paired_bootstrap_summary.json', 'shap_metadata.json', 'lime_metadata.json')}
    (a5 / 'manifest_a5.json').write_text(json.dumps(m5))
    ref = root / 'ref'
    ref.mkdir()
    for key, name in (('train', 'idx_train.npy'), ('validation', 'idx_val.npy'), ('test', 'idx_test.npy')):
        np.save(ref / name, splits[key])
    return dict(root=root, a4=a4, a5=a5, data=root / 'data.csv', ref=ref)


def run(c, tmp_path, mutate=None, mutate5=None, **kw):
    a4, a5 = tmp_path / 'a4', tmp_path / 'a5'
    shutil.copytree(c['a4'], a4)
    shutil.copytree(c['a5'], a5)
    if mutate:
        mutate(a4)
    if mutate5:
        mutate5(a5)
    args = dict(a4=a4, a5=a5, data=c['data'], ref_idx_dir=c['ref'])
    args.update(kw)
    return qa.verify(**args)


def fails(rep):
    return [r['check'] for r in rep.rows if r['status'] == 'FAIL']


def test_clean_run_has_no_fail(clean, tmp_path):
    rep = run(clean, tmp_path)
    assert fails(rep) == []
    assert rep.count('PASS') > 30


def test_status_is_flagged_as_not_official(clean, tmp_path):
    rep = run(clean, tmp_path)
    assert any(r['status'] == 'WARN' and 'chinh thuc' in r['check'] for r in rep.rows)


def edit_json(name, fn):
    def go(a4):
        p = a4 / name
        v = json.loads(p.read_text())
        fn(v)
        p.write_text(json.dumps(v))
        refresh(a4)
    return go


def edit_csv(name, fn):
    def go(a4):
        d = pd.read_csv(a4 / name)
        fn(d)
        d.to_csv(a4 / name, index=False)
        refresh(a4)
    return go


def test_raw_tamper_without_rehash_is_caught(clean, tmp_path):
    def go(a4):
        (a4 / 'threshold_search.json').write_text((a4 / 'threshold_search.json').read_text() + ' ')
    assert any('SHA-256' in f or 'lock' in f for f in fails(run(clean, tmp_path, go)))


def test_test_metric_tamper_after_rehash(clean, tmp_path):
    rep = run(clean, tmp_path, edit_csv('test_metrics.csv', lambda d: d.__setitem__('tp', d.tp + (np.arange(len(d)) == 1))))
    assert any('test_metrics' in f for f in fails(rep))


def test_wrong_selected_k(clean, tmp_path):
    k = json.loads((clean['a4'] / 'selection.json').read_text())['selected_feature_k']
    rep = run(clean, tmp_path, edit_json('selection.json', lambda v: v.__setitem__('selected_feature_k', 5 if k != 5 else 10)))
    assert any('Chon k' in f for f in fails(rep))


def test_wrong_final_model(clean, tmp_path):
    cur = json.loads((clean['a4'] / 'selection.json').read_text())['final_model']
    other = 'B1' if cur != 'B1' else 'B2'
    rep = run(clean, tmp_path, edit_json('selection.json', lambda v: v.__setitem__('final_model', other)))
    assert any('FINAL' in f for f in fails(rep))


def test_threshold_tie_rule_tamper(clean, tmp_path):
    def mutate(v):
        m = v['models']['B1']
        m['winner_grid_index'] += 1
        m['selected_threshold'] = float(GRID[m['winner_grid_index']])
    assert any('Nguong F2' in f for f in fails(run(clean, tmp_path, edit_json('threshold_search.json', mutate))))


def test_split_overlap_and_reference_mismatch(clean, tmp_path):
    def go(a4):
        with np.load(a4 / 'split_indices.npz') as z:
            s = {k: z[k].copy() for k in z.files}
        s['train'][0] = s['test'][0]
        np.savez_compressed(a4 / 'split_indices.npz', **s)
        refresh(a4)
    f = fails(run(clean, tmp_path, go))
    assert any('phu du' in x for x in f) and any('trung tung phan tu' in x for x in f)


def test_reference_idx_permuted_is_caught(clean, tmp_path):
    ref = tmp_path / 'ref2'
    shutil.copytree(clean['ref'], ref)
    arr = np.load(ref / 'idx_test.npy')
    np.save(ref / 'idx_test.npy', arr[::-1].copy())
    rep = run(clean, tmp_path, ref_idx_dir=ref)
    assert any('idx_test' in f for f in fails(rep))


def test_a1_a2_must_share_scores(clean, tmp_path):
    rep = run(clean, tmp_path, edit_csv('test_predictions.csv', lambda d: d.__setitem__('prob_A2', d.prob_A2 * 0.9)))
    assert any('prob_A1 == prob_A2' in f for f in fails(rep))


def test_lock_id_tamper(clean, tmp_path):
    def go(a4):
        v = json.loads((a4 / 'selection_lock.json').read_text())
        v['locked_at_utc'] = 'x'
        (a4 / 'selection_lock.json').write_text(json.dumps(v))
        man = json.loads((a4 / 'manifest.json').read_text())
        man['artifact_hashes']['selection_lock.json'] = sha(a4 / 'selection_lock.json')
        (a4 / 'manifest.json').write_text(json.dumps(man))
    assert any('lock_id' in f for f in fails(run(clean, tmp_path, go)))


def test_bootstrap_tamper_is_caught_after_rehash(clean, tmp_path):
    def go(a5):
        v = json.loads((a5 / 'paired_bootstrap_summary.json').read_text())
        v['comparisons']['B3_minus_B1']['ci95_low'] -= 0.01
        (a5 / 'paired_bootstrap_summary.json').write_text(json.dumps(v))
        refresh5(a5, clean['a4'])
    assert any('Bootstrap tu chay lai' in f for f in fails(run(clean, tmp_path, mutate5=go)))


def test_lime_case_mismatch(clean, tmp_path):
    def go(a5):
        v = json.loads((a5 / 'lime_metadata.json').read_text())
        v['cases']['FN']['details']['truth'] = 0
        (a5 / 'lime_metadata.json').write_text(json.dumps(v))
        refresh5(a5, clean['a4'])
    assert any('LIME' in f for f in fails(run(clean, tmp_path, mutate5=go)))


def test_shap_background_must_be_train(clean, tmp_path):
    def go(a5):
        v = json.loads((a5 / 'shap_metadata.json').read_text())
        v['background_source_row_indices'][0] = v['explained_source_row_indices'][0]
        (a5 / 'shap_metadata.json').write_text(json.dumps(v))
        refresh5(a5, clean['a4'])
    assert any('SHAP' in f for f in fails(run(clean, tmp_path, mutate5=go)))


def test_cross_reference_val_ap_warns_when_far(clean, tmp_path):
    rep = run(clean, tmp_path, ref_val_ap='B1:0.9,B2:0.0', ap_tol=0.01)
    assert sum(r['status'] == 'WARN' and 'tham chieu' in r['check'] for r in rep.rows) == 2


def test_missing_files_fail_cleanly(tmp_path):
    (tmp_path / 'empty').mkdir()
    rep = qa.verify(tmp_path / 'empty')
    assert fails(rep) == ['Du file A4']


def test_cli_exit_code(clean, tmp_path):
    assert qa.main(['--a4-dir', str(clean['a4']), '--a5-dir', str(clean['a5']), '--data', str(clean['data']),
                    '--ref-idx-dir', str(clean['ref']), '--report', str(tmp_path / 'r.json')]) == 0
    assert (tmp_path / 'r.json').is_file()