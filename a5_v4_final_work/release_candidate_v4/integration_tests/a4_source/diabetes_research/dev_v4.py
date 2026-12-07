"""Locked A4 V4 training/validation only. Never invokes the V3 combined runner."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import resource
import re
import shutil
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .core import F2_GRID, dataset_audit, f2_threshold_curve, load_dataset, metrics_at_threshold, sha256_file
from .modeling import FoldAwareXGB, fit_primary_pipeline, make_primary_pipeline, model_configuration, primary_ranking_record
from .shared_splits import CANONICAL_ARCHIVE_SHA256, CANONICAL_DATASET_SHA256, array_sha256, verify_shared_split
from .v4_policy import BOOTSTRAP_PAIRS, FINAL_CANDIDATES, GRID_VALUES, configurations, select_configuration, select_final, select_reduced

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ROOT / 'v4_support'
SCOPE = 'DEV_TRAIN_VALIDATION_ONLY'
LOCK_HASH = '6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d'


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def source_identity():
    paths = list((ROOT/'src'/'diabetes_research').glob('*.py')) + list((ROOT/'research'/'lead_modeling'/'a4_a5'/'scripts').glob('*.py'))
    paths += list(SUPPORT.glob('*')) + [ROOT/'shared_splits'/'shared_split_indices.npz', ROOT/'shared_splits'/'shared_split_manifest.json']
    files = {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths) if p.is_file()}
    return {'files': files, 'sha256': hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()}


def environment():
    expected = {}
    for line in (SUPPORT/'audited-freeze.txt').read_text().splitlines():
        if '==' in line and not line.startswith(('#', '-')):
            name, version = line.split('==', 1)
            expected[name] = version
    actual = {name: metadata.version(name) for name in expected}
    normalize=lambda name: re.sub(r'[-_.]+','-',name).lower()
    installed={normalize(d.metadata['Name']):d.version for d in metadata.distributions() if d.metadata.get('Name')}
    required={normalize(k):v for k,v in expected.items()}
    required['uet-diabetes-research']='0.3.0'
    if (len(expected) != 48 or actual != expected or installed != required or platform.python_version() != '3.13.18'
        or platform.system() != 'Linux' or platform.machine() != 'x86_64'):
        raise ValueError('Audited 48-distribution environment or Python 3.13.18 mismatch')
    if sha256_file(SUPPORT/'requirements-lock.txt') != LOCK_HASH:
        raise ValueError('Audited environment lock mismatch')
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': actual, 'lock_sha256': LOCK_HASH}


def subject():
    return {'scope': SCOPE, 'protocol_sha256': sha256_file(SUPPORT/'protocol_v4.json'),
            'source': source_identity(), 'environment_lock_sha256': LOCK_HASH,
            'dataset_sha256': CANONICAL_DATASET_SHA256, 'split_sha256': CANONICAL_ARCHIVE_SHA256}


def require_authorization(path, expected_subject):
    if not path:
        raise PermissionError('Explicit human DEV authorization required')
    approval = json.loads(Path(path).read_text(encoding='utf-8'))
    if (approval.get('status') != 'APPROVED' or approval.get('subject') != expected_subject
        or not all(isinstance(approval.get(k),str) and approval[k].strip() for k in ('approver', 'approved_at', 'reference'))
        or approval.get('decisions_approved') is not True):
        raise PermissionError('DEV authorization missing, incomplete, or does not bind this exact source and protocol')
    return approval


def validate_config(c):
    fixed={'logistic_solver':'lbfgs','logistic_max_iter':5000,'class_weight':None,'n_jobs':2,
           'xgb_tree_method':'hist','xgb_objective':'binary:logistic','xgb_importance_type':'gain',
           'xgb_min_child_weight':1,'xgb_subsample':1.0,'xgb_colsample_bytree':1.0,'xgb_reg_lambda':1.0}
    required={'protocol':'A4_V4_DEV_1','scope':SCOPE,'seed':42,'cv_folds':3,
              'grid_tie':'first_in_locked_order','reduced_tolerance_ap':0.01,
              'reduced_numeric_tolerance':1e-12,'reduced_fallback':'A2','a3_21_role':'diagnostic_only',
              'weighting':'per_fit_scale_pos_weight_N0_over_N1','fixed':fixed,
              'bootstrap':{'attempts':1000,'seed':42,'interval':'95_percentile_linear',
                           'single_class':'exclude_without_replacement','shared_indices':True,
                           'comparisons':['B2_minus_B1','B3_minus_B1','A1_minus_B3','REDUCED_minus_A2','FINAL_minus_B3'],
                           'sampling':'paired with replacement','identical_aliases':'exact zero',
                           'execution':'future held-out only; prohibited during DEV'}}
    if any(c.get(k)!=v for k,v in required.items()):
        raise ValueError('Protocol configuration differs from implemented fixed policy')
    expected_grids={family:{key:list(values) for key,values in params.items()} for family,params in GRID_VALUES.items()}
    expected_orders={'B1':['C'],'B2':['n_estimators','max_depth'],'B3':['n_estimators','learning_rate','max_depth']}
    if c.get('grid_values') != expected_grids or c.get('grid_parameter_order') != expected_orders:
        raise ValueError('Grid values or order differ from implementation')
    if c.get('final_tie') != list(FINAL_CANDIDATES):
        raise ValueError('FINAL candidate order differs from frozen order')
    if set(c.get('grid_parameter_order',{})) != {'B1','B2','B3'}:
        raise ValueError('Incomplete grid orders')
    for family,order in c['grid_parameter_order'].items(): configurations(family,order)
    if len(c.get('final_tie',[]))!=len(FINAL_CANDIDATES) or set(c['final_tie'])!=set(FINAL_CANDIDATES):
        raise ValueError('Invalid FINAL tie order')
    return c


def estimators():
    return {'B1': Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(solver='lbfgs',max_iter=5000,class_weight=None,random_state=42))]),
            'B2': Pipeline([('model',RandomForestClassifier(class_weight=None,random_state=42,n_jobs=2))]),
            'B3': Pipeline([('model',FoldAwareXGB(weight_mode='none',random_state=42,n_jobs=2,importance_type='gain'))])}


def tune(estimator, grid, X, y, folds, family):
    rows=[]; scores={}
    for i, params in enumerate(grid):
        config_id=f'{family}-{i:02d}'; aps=[]; times=[]
        for tr, va in folds:
            m=clone(estimator).set_params(**{'model__'+k:v for k,v in params.items()})
            start=time.perf_counter(); m.fit(X.iloc[tr],y.iloc[tr]); times.append(time.perf_counter()-start)
            aps.append(float(average_precision_score(y.iloc[va],m.predict_proba(X.iloc[va])[:,1])))
        mean=float(np.mean(aps)); scores[config_id]=mean
        rows.append({'model':family,'configuration_id':config_id,'parameters':json.dumps(params,sort_keys=True),
                     'mean_cv_ap':mean,'std_cv_ap':float(np.std(aps)),
                     **{f'fold_{i}_ap':v for i,v in enumerate(aps)}, **{f'fold_{i}_fit_seconds':v for i,v in enumerate(times)}})
    best=select_configuration(scores,tie_order=list(scores)); index=list(scores).index(best)
    model=clone(estimator).set_params(**{'model__'+k:v for k,v in grid[index].items()})
    started=time.perf_counter(); model.fit(X,y)
    return model,rows,{'configuration_id':best,'params':grid[index],'refit_seconds':time.perf_counter()-started}


def _train_validate(Xt, yt, Xv, yv, out, config):
    """Train on supplied training frame, predict only supplied validation frame."""
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
    folds=list(cv.split(Xt,yt)); ids=Xt.index.to_numpy(dtype=np.int64)
    np.savez_compressed(out/'cv_fold_indices.npz',**{f'fold_{i}_{kind}':ids[ix] for i,(tr,va) in enumerate(folds) for kind,ix in [('train',tr),('validation',va)]})
    models={'B0':DummyClassifier(strategy='prior').fit(Xt,yt)}; trace=[]; winners={}
    for name,est in estimators().items():
        grid=configurations(name,config['grid_parameter_order'][name])
        model,rows,winner=tune(est,grid,Xt,yt,folds,name); models[name]=model; trace.extend(rows); winners[name]=winner
    pd.DataFrame(trace).to_csv(out/'cv_results.csv',index=False)
    params=models['B3'].named_steps['model'].get_params()
    models['A1']=Pipeline([('model',FoldAwareXGB(**{**params,'weight_mode':'balanced'}))]).fit(Xt,yt)
    models['A2']=models['A1']
    fold_records=[]; fold_rows=[]; rankings={}
    for k in (21,15,10,5):
        for i,(tr,va) in enumerate(folds):
            start=time.perf_counter(); model=fit_primary_pipeline(make_primary_pipeline(params,k),Xt.iloc[tr],yt.iloc[tr],ids[tr])
            ap=float(average_precision_score(yt.iloc[va],model.predict_proba(Xt.iloc[va])[:,1]))
            rec={'model':f'A3-{k}','fold':i,'average_precision':ap,'fit_seconds':time.perf_counter()-start,
                 'validation_source_indices_sha256':array_sha256(ids[va]),**primary_ranking_record(model)}
            fold_records.append(rec); fold_rows.append({key:rec[key] for key in ('model','fold','average_precision','fit_seconds')})
        model=fit_primary_pipeline(make_primary_pipeline(params,k),Xt,yt,ids); models[f'A3-{k}']=model
        rankings[f'A3-{k}']=primary_ranking_record(model)
    dump(out/'feature_selection_folds.json',{'records':fold_records,'note':'conditional on B3 tuning using same folds; not nested CV'})
    pd.DataFrame(fold_rows).to_csv(out/'feature_selection_cv.csv',index=False)
    dump(out/'feature_rankings.json',rankings)
    features={key:(list(Xt.columns[model.named_steps['selection'].get_support()]) if key.startswith('A3-') else list(Xt.columns)) for key,model in models.items()}
    dump(out/'feature_sets.json',features)
    prob={key:model.predict_proba(Xv)[:,1] for key,model in models.items() if key != 'A2'}; prob['A2']=prob['A1']
    thresholds={}; curves={}; rows=[]; refs=[]
    for key,p in prob.items():
        curve=f2_threshold_curve(yv,p); ix=int(np.argmax(curve)); thresholds[key]=float(F2_GRID[ix])
        curves[key]={'grid':F2_GRID.tolist(),'f2_values':curve.tolist(),'winner_grid_index':ix,'threshold':thresholds[key]}
        threshold=0.5 if key=='A1' else thresholds[key]
        for dest,t in ((rows,threshold),(refs,0.5)):
            vals=metrics_at_threshold(yv,p,t); pred=(p>=t).astype(int)
            vals.update(f1_macro=float(f1_score(yv,pred,average='macro',zero_division=0)),mcc=float(matthews_corrcoef(yv,pred)),balanced_accuracy=float(balanced_accuracy_score(yv,pred)))
            dest.append({'model':key,'split':'validation',**vals})
    dump(out/'threshold_search.json',curves); pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False); pd.DataFrame(refs).to_csv(out/'validation_reference_metrics.csv',index=False)
    np.savez_compressed(out/'validation_predictions.npz',row_index=Xv.index.to_numpy(dtype=np.int64),y_true=yv.to_numpy(),**prob)
    aps={key:float(average_precision_score(yv,p)) for key,p in prob.items()}
    counts={key:len(features[key]) for key in FINAL_CANDIDATES}
    final=select_final({key:aps[key] for key in FINAL_CANDIDATES},counts,tie_order=config['final_tie'])
    reduced=select_reduced(aps['A2'],{k:aps[f'A3-{k}'] for k in (15,10,5)},tolerance=config['reduced_numeric_tolerance'],fallback=config['reduced_fallback'])
    selection={'final_model':final,'reduced_model':reduced,'final_threshold':thresholds[final], 'thresholds':thresholds,'validation_ap':aps,'candidate_order':list(FINAL_CANDIDATES),'a3_21_role':config['a3_21_role'],'feature_counts':counts,'bootstrap_pairs':[{'id':a,'left':b,'right':c} for a,b,c in BOOTSTRAP_PAIRS], 'selected_configs':winners}
    dump(out/'selection.json',selection)
    joblib.dump({'models':models,'aliases':{'FINAL':final,'REDUCED':reduced,'A2':'A1'},'feature_sets':features,'selection':selection},out/'fitted_models.joblib',compress=3)
    settings=model_configuration(models)
    settings['B3_native_xgboost']=models['B3'].named_steps['model'].core_.get_xgb_params()
    settings['A1_native_xgboost']=models['A1'].named_steps['model'].core_.get_xgb_params()
    return selection,settings


def verify_artifacts(out, *, expected_manifest_sha256=None):
    """Verify all recorded bytes and selection lock before loading serialized models."""
    out=Path(out)
    if expected_manifest_sha256 is not None and sha256_file(out/'manifest.json') != expected_manifest_sha256:
        raise ValueError('Manifest differs from independently approved digest')
    manifest=json.loads((out/'manifest.json').read_text())
    inventory=json.loads((out/'artifact_inventory.json').read_text())
    if manifest.get('artifact_sha256') != inventory:
        raise ValueError('Manifest artifact hashes differ from inventory')
    if sha256_file(out/'artifact_inventory.json') != manifest['artifact_inventory_sha256']:
        raise ValueError('Artifact inventory changed')
    if sha256_file(out/'selection_lock.json') != manifest['selection_lock_sha256']:
        raise ValueError('Selection lock changed')
    for name,digest in inventory.items():
        p=out/name
        if p.parent != out or not p.is_file() or sha256_file(p)!=digest:
            raise ValueError(f'Artifact checksum mismatch: {name}')
    lock=json.loads((out/'selection_lock.json').read_text())
    for name,digest in lock['artifacts'].items():
        if inventory.get(name)!=digest:
            raise ValueError('Selection lock or inventory mismatch')
    if manifest['scope'] != SCOPE or manifest['held_out_prediction_performed'] is not False:
        raise ValueError('Invalid DEV scope')
    return manifest


def load_locked_models(out, *, expected_manifest_sha256):
    """Future consumer: verify an independently held manifest digest before unpickling."""
    if not expected_manifest_sha256:
        raise ValueError('An independently approved manifest digest is required')
    verify_artifacts(out, expected_manifest_sha256=expected_manifest_sha256)
    return joblib.load(Path(out)/'fitted_models.joblib')


def run(data_path, archive, split_manifest, output, approval_path):
    start=time.perf_counter(); started=datetime.now(timezone.utc).isoformat()
    approval=require_authorization(approval_path,subject())
    approval_hash=sha256_file(approval_path)
    env=environment()
    data_path=Path(data_path).resolve(); archive=Path(archive).resolve(); split_manifest=Path(split_manifest).resolve(); out=Path(output).resolve()
    if out.exists(): raise FileExistsError('Output directory must be new and immutable')
    if sha256_file(data_path)!=CANONICAL_DATASET_SHA256 or sha256_file(archive)!=CANONICAL_ARCHIVE_SHA256:
        raise ValueError('Canonical dataset or split archive hash mismatch')
    splits,split_info=verify_shared_split(data_path,archive,split_manifest)
    X,y=load_dataset(data_path)
    if sha256_file(data_path)!=CANONICAL_DATASET_SHA256: raise ValueError('Dataset changed during verification')
    audit=dataset_audit(X,y)
    Xt=X.iloc[splits['train']].copy(); yt=y.iloc[splits['train']].copy()
    Xv=X.iloc[splits['validation']].copy(); yv=y.iloc[splits['validation']].copy()
    # No test-row subset is constructed or passed to fitting, scoring, or selection.
    config=validate_config(json.loads((SUPPORT/'protocol_v4.json').read_text()))
    out.mkdir(parents=True,exist_ok=False)
    (out/'execution.log').write_text(f'{started} DEV started; no held-out scoring permitted\n',encoding='utf-8')
    dump(out/'environment.json',env); (out/'versions.txt').write_text('\n'.join(f'{k}=={v}' for k,v in env['packages'].items())+'\n')
    shutil.copyfile(SUPPORT/'requirements-lock.txt',out/'requirements-lock.txt'); shutil.copyfile(archive,out/'split_indices.npz')
    dump(out/'dataset_audit.json',audit); dump(out/'runtime_config.json',config)
    selection,model_config=_train_validate(Xt,yt,Xv,yv,out,config)
    identity=subject()
    if identity != approval['subject'] or sha256_file(approval_path)!=approval_hash or sha256_file(data_path)!=CANONICAL_DATASET_SHA256 or sha256_file(archive)!=CANONICAL_ARCHIVE_SHA256:
        raise ValueError('Approved source or data changed during execution')
    dump(out/'selection_lock.json',{'scope':SCOPE,'subject':identity,'selection':selection,
        'artifacts':{p.name:sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('execution.log',)}})
    elapsed=time.perf_counter()-start
    (out/'execution.log').write_text((out/'execution.log').read_text()+f'{datetime.now(timezone.utc).isoformat()} DEV finished, {elapsed:.6f} seconds; no held-out prediction or evaluation\n')
    (out/'README.md').write_text('A4 V4 DEV train/validation only. No held-out prediction, test metrics, or test-derived selection occurred. This is not official A4/A5 test completion. Verify manifest and artifact inventory before loading serialized models.\n')
    inventory={p.name:sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    dump(out/'artifact_inventory.json',inventory)
    cv_hashes={}
    with np.load(out/'cv_fold_indices.npz',allow_pickle=False) as folds:
        cv_hashes={name:array_sha256(folds[name]) for name in folds.files}
    manifest={'schema':'A4_V4_DEV_MANIFEST_1','scope':SCOPE,'protocol_version':config['protocol'],
        'started_at_utc':started,'completed_at_utc':datetime.now(timezone.utc).isoformat(),'duration_seconds':time.perf_counter()-start,
        'resource_evidence':{'max_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'platform':sys.platform},
        'source_identity':identity['source'],'dataset_sha256':CANONICAL_DATASET_SHA256,'split_sha256':CANONICAL_ARCHIVE_SHA256,
        'cv_fold_indices_sha256':cv_hashes,'environment':env,'model_configurations':model_config,
        'final_model':selection['final_model'],'reduced_model':selection['reduced_model'],'thresholds':selection['thresholds'],
        'validation_ap':selection['validation_ap'],'approval':{'approver':approval['approver'],'reference':approval['reference'],'approved_at':approval['approved_at'],'authorization_sha256':approval_hash},
        'artifact_sha256':inventory, 'artifact_inventory_sha256':sha256_file(out/'artifact_inventory.json'),'selection_lock_sha256':sha256_file(out/'selection_lock.json'),
        'held_out_prediction_performed':False,'held_out_evaluation_performed':False,'test_derived_selection_performed':False,'official_a4_a5_test_complete':False}
    dump(out/'manifest.json',manifest); verify_artifacts(out)
    return out


def main():
    parser=argparse.ArgumentParser(description='A4 V4 DEV: train and validation only')
    parser.add_argument('--subject',action='store_true',help='Print exact approval subject; do not run')
    parser.add_argument('--authorization'); parser.add_argument('--data'); parser.add_argument('--split',default=str(ROOT/'shared_splits'/'shared_split_indices.npz'))
    parser.add_argument('--split-manifest',default=str(ROOT/'shared_splits'/'shared_split_manifest.json')); parser.add_argument('--output')
    args=parser.parse_args()
    if args.subject:
        print(json.dumps(subject(),indent=2,sort_keys=True)); return
    if not args.authorization or not args.data or not args.output:
        parser.error('DEV execution requires --authorization, --data and --output')
    print(run(args.data,args.split,args.split_manifest,args.output,args.authorization))

if __name__=='__main__': main()
