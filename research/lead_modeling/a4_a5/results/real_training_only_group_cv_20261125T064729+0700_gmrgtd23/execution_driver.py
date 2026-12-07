"""Execute unchanged V3 training-only CV helper with auditable fit/predict guards."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import shutil
import sys
import time
import hashlib
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score
from diabetes_research import group_sensitivity, modeling
from diabetes_research.core import load_dataset, sha256_file, versions, write_json
from diabetes_research.paths import REPOSITORY_ROOT, COMPONENT_ROOT, PROTOCOL_PATH, AMENDMENTS_PATH
from diabetes_research.provenance import (read_json, validate_protocol, snapshot_protocol, source_identity,
                                         start_execution, finish_execution, artifact_hashes)
from diabetes_research.shared_splits import verify_shared_split, array_sha256, CANONICAL_DATASET_SHA256, CANONICAL_ARCHIVE_SHA256

QA=Path('/private/tmp/uet-real-train-group-gmrgtd23')
OUT=Path((QA/'planned_output.txt').read_text().strip())
LABEL='TRAINING_ONLY_SENSITIVITY_ANALYSIS'
execution,started=start_execution('training_only_group_sensitivity')
protocol=yaml.safe_load(PROTOCOL_PATH.read_bytes())
validate_protocol(protocol)
amendment=read_json(AMENDMENTS_PATH)
sensitivity=protocol['sensitivity']
decision=amendment['decisions']['group_sensitivity']
assert decision['status']=='APPROVED' and decision['frozen_estimator']==sensitivity['frozen_estimator']
assert sensitivity['cv_folds']==3 and sensitivity['seed']==42 and sensitivity['cv_std_ddof']==0
assert sensitivity['cv_scope']=='primary training rows only' and sensitivity['use_for_pipeline_selection'] is False
assert sensitivity['cv_methods']==['StratifiedKFold','StratifiedGroupKFold']
assert sensitivity['outer_heldout_evaluation'] is False
assert sensitivity['frozen_estimator']['family']=='FoldAwareXGB'
identity=source_identity()
assert identity['git_branch']=='integration/a4-a5-v3'
CSV=COMPONENT_ROOT/'data/diabetes_binary_health_indicators_BRFSS2015.csv'
ARCHIVE=REPOSITORY_ROOT/'shared_splits/shared_split_indices.npz'
SHARED_MANIFEST=REPOSITORY_ROOT/'shared_splits/shared_split_manifest.json'
primary,split_record=verify_shared_split(CSV,ARCHIVE,SHARED_MANIFEST)
X,y=load_dataset(CSV)
assert X.shape==(253680,21) and sha256_file(CSV)==CANONICAL_DATASET_SHA256
assert sha256_file(ARCHIVE)==CANONICAL_ARCHIVE_SHA256
train_ids=primary['train'].copy()
Xtrain=X.iloc[train_ids].copy()  # Preserve original CSV source IDs as DataFrame index.
ytrain=y.iloc[train_ids].to_numpy(dtype=int)
assert np.array_equal(Xtrain.index.to_numpy(),train_ids)
assert len(train_ids)==177576 and ytrain.sum()==24742
# No outer partition, grouping, model fit or AP measurement is constructed outside primary train.
groups=group_sensitivity.exact_feature_groups(Xtrain)
plans=group_sensitivity.sensitivity_cv_plans(Xtrain,ytrain,n_folds=3,seed=42)
assert np.unique(groups).size==162300
frozen=modeling.FoldAwareXGB(**sensitivity['frozen_estimator']['parameters'])
estimator=Pipeline([('model',frozen)])
effective_params=frozen.get_params()
assert effective_params['weight_mode']=='none'
expected=[(method,fold,tr,va) for method,folds in plans.items() for fold,(tr,va) in enumerate(folds)]
fold_arrays={f'{method}_fold_{fold}_{part}_source_ids':train_ids[ix]
             for method,fold,tr,va in expected for part,ix in [('train',tr),('validation',va)]}
for method,fold,tr,va in expected:
    assert not np.intersect1d(train_ids[tr],train_ids[va]).size
    assert not np.intersect1d(train_ids[np.r_[tr,va]],primary['validation']).size
    assert not np.intersect1d(train_ids[np.r_[tr,va]],primary['test']).size
    if method=='group':assert not np.intersect1d(groups[tr],groups[va]).size
# Fail rather than retune/change folds if any check above disagrees.
OUT.mkdir(parents=True,exist_ok=False)
snapshot_protocol(OUT)
shutil.copyfile(Path(__file__),OUT/'execution_driver.py')
shutil.copyfile(ARCHIVE,OUT/'canonical_shared_split_indices.npz')
shutil.copyfile(SHARED_MANIFEST,OUT/'canonical_shared_split_manifest.json')
shutil.copyfile(COMPONENT_ROOT/'docs/PRIMARY_SELECTOR_IMPLEMENTATION_REPORT.md',OUT/'selector_implementation_report_snapshot.md')
write_json(OUT/'source_identity.json',identity)
write_json(OUT/'versions.json',versions())
write_json(OUT/'primary_split_identity.json',dict(analysis_scope=LABEL,**split_record))
write_json(OUT/'frozen_estimator.json',dict(analysis_scope=LABEL,protocol_frozen=sensitivity['frozen_estimator'],
                                        effective=modeling.model_configuration({'sensitivity':estimator}),
                                        fitted_preprocessing='none; all original 21 numeric features preserved'))
write_json(OUT/'execution_authorization.json',dict(
    analysis_scope=LABEL,date_local='2026-11-25',timezone='Asia/Ho_Chi_Minh',
    authorization='Explicit user request to execute and verify real-data training-only GroupSplit AP sensitivity; no official A4/A5 or held-out evaluation authorized',
    official_evaluation_release=amendment['decisions']['official_run_release']['status'],
    entrypoint='group_sensitivity.compare_train_only_cv_ap',
    reason_for_direct_helper='Convenience runner also builds full-corpus outer diagnostics; direct helper preserves approved CV and restricts new fold construction/measurement to primary train',
    no_tuning=True,no_model_selection=True,no_threshold_selection=True,no_feature_selection=True))
np.save(OUT/'primary_train_source_ids.npy',train_ids,allow_pickle=False)
np.save(OUT/'primary_train_exact_x_group_ids.npy',groups,allow_pickle=False)
np.savez_compressed(OUT/'primary_train_cv_indices.npz',**fold_arrays)
write_json(OUT/'preflight_acceptance.json',dict(
    analysis_scope=LABEL,run_id=execution['run_id'],dataset_sha256=CANONICAL_DATASET_SHA256,
    source_files_sha256=identity['source_files_sha256'],split_archive_sha256=CANONICAL_ARCHIVE_SHA256,
    training_source_ids_sha256=array_sha256(train_ids),training_cv_indices_sha256=sha256_file(OUT/'primary_train_cv_indices.npz'),
    original_feature_names=list(Xtrain.columns),primary_train_rows=len(train_ids),
    primary_train_positive_count=int(ytrain.sum()),primary_train_unique_groups=int(np.unique(groups).size),
    grouped_fold_overlap_zero=True,all_cv_rows_within_primary_train=True,folds=3,seed=42,std_ddof=0,
    frozen_configuration_matches_yaml_and_amendment=True,validation_test_performance_not_accessed=True))
print('Preflight passed: 177576 training rows, 162300 exact-X groups; 6 frozen fits.',flush=True)

# Instrument only the runtime calls; module files and scientific configuration remain unchanged.
original_fit=modeling.FoldAwareXGB.fit
original_predict=modeling.FoldAwareXGB.predict_proba
models={};fit_audit=[];predictions={};next_fit=0;next_predict=0

def guarded_fit(self,Xfit,yfit):
    global next_fit
    method,fold,tr,va=expected[next_fit]
    assert self.get_params()==effective_params
    assert list(Xfit.columns)==list(Xtrain.columns)
    assert np.array_equal(Xfit.index.to_numpy(),train_ids[tr])
    assert np.array_equal(np.asarray(yfit),ytrain[tr])
    fitted=original_fit(self,Xfit,yfit)
    assert self.weight_ratio_==1.0 and self.core_.get_params()['scale_pos_weight']==1.0
    assert np.array_equal(self.fit_source_row_indices_,train_ids[tr])
    key=f'{method}_fold_{fold}'
    models[key]=self
    fit_audit.append(dict(method=method,fold=fold,train_rows=len(tr),validation_rows=len(va),
        fitted_source_indices_sha256=array_sha256(self.fit_source_row_indices_),
        fitted_label_sha256=self.fit_label_sha256_,class_weight_ratio=self.weight_ratio_,
        actual_xgboost_configuration=self.core_.get_params(),all_fitted_features=list(self.feature_names_in_)))
    next_fit+=1
    print(f'{method} fold {fold+1}/3 fitted on {len(tr)} canonical training rows.',flush=True)
    return fitted

def guarded_predict(self,Xvalid):
    global next_predict
    method,fold,tr,va=expected[next_predict]
    key=f'{method}_fold_{fold}'
    assert self is models[key] and list(Xvalid.columns)==list(Xtrain.columns)
    assert np.array_equal(Xvalid.index.to_numpy(),train_ids[va])
    prob=original_predict(self,Xvalid)
    predictions[key+'_source_ids']=train_ids[va]
    predictions[key+'_y_true']=ytrain[va]
    predictions[key+'_positive_probability']=prob[:,1]
    fit_audit[next_predict]['independent_ap']=float(average_precision_score(ytrain[va],prob[:,1]))
    next_predict+=1
    return prob

modeling.FoldAwareXGB.fit=guarded_fit
modeling.FoldAwareXGB.predict_proba=guarded_predict
try:
    report=group_sensitivity.compare_train_only_cv_ap(Xtrain,ytrain,estimator,n_folds=3,seed=42,source_row_indices=train_ids)
finally:
    modeling.FoldAwareXGB.fit=original_fit
    modeling.FoldAwareXGB.predict_proba=original_predict
assert next_fit==next_predict==6
assert not hasattr(estimator.named_steps['model'],'core_')
for row,audit in zip(report.fold_details,fit_audit):
    assert row['ap']==audit['independent_ap'] and row['train_source_indices_sha256']==audit['fitted_source_indices_sha256']
write_json(OUT/'train_cv_ap_sensitivity.json',dict(analysis_scope=LABEL,run_id=execution['run_id'],**report.to_dict()))
write_json(OUT/'fold_fit_audit.json',dict(analysis_scope=LABEL,run_id=execution['run_id'],fits=fit_audit))
table=pd.DataFrame(report.fold_details)
table.insert(0,'analysis_scope',LABEL)
table.to_csv(OUT/'train_cv_fold_details.csv',index=False)
np.savez_compressed(OUT/'primary_train_cv_predictions.npz',**predictions)
joblib.dump(dict(analysis_scope=LABEL,run_id=execution['run_id'],source_files_sha256=identity['source_files_sha256'],
                 dataset_sha256=CANONICAL_DATASET_SHA256,models=models),OUT/'training_cv_fitted_models.joblib',compress=3)
assert source_identity()['file_hashes']==identity['file_hashes'] and sha256_file(CSV)==CANONICAL_DATASET_SHA256
manifest=dict(**finish_execution(execution,started),manifest_version=3,status=LABEL,analysis_scope=LABEL,
    date_local='2026-11-25',timezone='Asia/Ho_Chi_Minh',dataset_path=str(CSV),dataset_sha256=CANONICAL_DATASET_SHA256,
    source_files_sha256=identity['source_files_sha256'],execution_driver_sha256=sha256_file(OUT/'execution_driver.py'),
    protocol_sha256=sha256_file(OUT/'config.yaml'),amendment_sha256=sha256_file(OUT/'protocol_amendments.json'),
    canonical_split_archive_sha256=CANONICAL_ARCHIVE_SHA256,shared_split_manifest_sha256=sha256_file(SHARED_MANIFEST),
    primary_train_source_ids_sha256=array_sha256(train_ids),cv_fold_archive_sha256=sha256_file(OUT/'primary_train_cv_indices.npz'),
    primary_train_rows=len(train_ids),primary_train_positive_count=int(ytrain.sum()),
    primary_train_positive_prevalence=float(ytrain.mean()),primary_train_groups=int(np.unique(groups).size),
    cv_design_id=group_sensitivity.CV_DESIGN_ID,group_definition=group_sensitivity.GROUP_DEFINITION,
    cv_folds=3,cv_seed=42,cv_shuffle=True,std_ddof=0,fits=6,full_training_refit=False,
    frozen_estimator=sensitivity['frozen_estimator'],hyperparameter_tuning=False,feature_selection=False,
    threshold_selection=False,primary_model_selection=False,heldout_performance_measured=False,
    official_a4_a5_executed=False,outer_diagnostics_constructed=False,
    primary_train_only_fitting_fold_construction_and_ap=True,grouped_overlap_zero=True,
    artifact_hashes=artifact_hashes(OUT))
write_json(OUT/'manifest_group_sensitivity.json',manifest)
print('Training-only CV complete:',OUT,flush=True)
print(table[['method','fold','ap','n_train','n_valid','train_groups','valid_groups','groups_cross_train_valid']].to_string(index=False),flush=True)
print('Mean AP stratified:',report.stratified_cv_ap_mean,'std:',report.stratified_cv_ap_std,flush=True)
print('Mean AP grouped:',report.group_cv_ap_mean,'std:',report.group_cv_ap_std,flush=True)
print('Group minus stratified mean AP:',report.delta_ap_group_minus_stratified,flush=True)
