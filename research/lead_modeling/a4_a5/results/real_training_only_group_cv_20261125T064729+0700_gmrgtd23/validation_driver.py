"""Read-only fit-scope/probability/AP validation for the saved real training-only run."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score
from diabetes_research import group_sensitivity, modeling
from diabetes_research.core import load_dataset, sha256_file, versions, write_json
from diabetes_research.paths import REPOSITORY_ROOT, PROTOCOL_PATH, AMENDMENTS_PATH
from diabetes_research.provenance import read_json, source_identity, artifact_hashes, validate_protocol
from diabetes_research.shared_splits import verify_shared_split, array_sha256, CANONICAL_DATASET_SHA256, CANONICAL_ARCHIVE_SHA256

QA=Path('/private/tmp/uet-real-train-group-gmrgtd23')
OUT=Path((QA/'planned_output.txt').read_text().strip())
LABEL='TRAINING_ONLY_SENSITIVITY_ANALYSIS'
manifest=read_json(OUT/'manifest_group_sensitivity.json')
assert manifest['status']==manifest['analysis_scope']==LABEL
assert manifest['artifact_hashes']==artifact_hashes(OUT,list(manifest['artifact_hashes']))
identity=source_identity()
assert read_json(OUT/'source_identity.json')['file_hashes']==identity['file_hashes']
assert manifest['source_files_sha256']==identity['source_files_sha256']
assert read_json(OUT/'versions.json')==versions()
assert (OUT/'config.yaml').read_bytes()==PROTOCOL_PATH.read_bytes()
assert (OUT/'protocol_amendments.json').read_bytes()==AMENDMENTS_PATH.read_bytes()
protocol=yaml.safe_load((OUT/'config.yaml').read_bytes());validate_protocol(protocol)
amendment=read_json(OUT/'protocol_amendments.json')
frozen=protocol['sensitivity']['frozen_estimator']
assert frozen==amendment['decisions']['group_sensitivity']['frozen_estimator']==manifest['frozen_estimator']
primary,split_identity=verify_shared_split(manifest['dataset_path'],OUT/'canonical_shared_split_indices.npz',OUT/'canonical_shared_split_manifest.json')
assert manifest['dataset_sha256']==CANONICAL_DATASET_SHA256
assert manifest['canonical_split_archive_sha256']==CANONICAL_ARCHIVE_SHA256
X,y=load_dataset(manifest['dataset_path'])
train_ids=primary['train'];Xt=X.iloc[train_ids];yt=y.iloc[train_ids].to_numpy(dtype=int)
groups=group_sensitivity.exact_feature_groups(Xt)
assert len(Xt)==177576 and Xt.shape[1]==21 and yt.sum()==24742 and np.unique(groups).size==162300
assert np.array_equal(np.load(OUT/'primary_train_source_ids.npy',allow_pickle=False),train_ids)
assert np.array_equal(np.load(OUT/'primary_train_exact_x_group_ids.npy',allow_pickle=False),groups)
plans=group_sensitivity.sensitivity_cv_plans(Xt,yt,n_folds=3,seed=42)
expected=[(method,fold,tr,va) for method,folds in plans.items() for fold,(tr,va) in enumerate(folds)]
with np.load(OUT/'primary_train_cv_indices.npz',allow_pickle=False) as stored:
    expected_arrays={f'{method}_fold_{fold}_{part}_source_ids':train_ids[ix]
                     for method,fold,tr,va in expected for part,ix in [('train',tr),('validation',va)]}
    assert set(stored.files)==set(expected_arrays)
    assert all(np.array_equal(stored[key],value) for key,value in expected_arrays.items())
    for values in expected_arrays.values():
        assert values.dtype.kind in 'iu' and len(np.unique(values))==len(values)
        assert np.isin(values,train_ids).all()
        assert not np.intersect1d(values,primary['validation']).size
        assert not np.intersect1d(values,primary['test']).size
assert manifest['cv_fold_archive_sha256']==sha256_file(OUT/'primary_train_cv_indices.npz')
# Artifact hashes above are checked before loading the trusted local registry.
registry=joblib.load(OUT/'training_cv_fitted_models.joblib')
assert registry['run_id']==manifest['run_id'] and registry['analysis_scope']==LABEL
assert registry['source_files_sha256']==manifest['source_files_sha256'] and registry['dataset_sha256']==CANONICAL_DATASET_SHA256
assert list(registry['models'])==[f'{method}_fold_{fold}' for method,fold,tr,va in expected]
report=read_json(OUT/'train_cv_ap_sensitivity.json')
audit=read_json(OUT/'fold_fit_audit.json')
assert audit['analysis_scope']==report['analysis_scope']==LABEL
assert report['scope']=='primary_training_only' and report['used_for_model_selection'] is False
assert len(report['fold_details'])==len(audit['fits'])==6
rows=[]
params=modeling.FoldAwareXGB(**frozen['parameters']).get_params()
with np.load(OUT/'primary_train_cv_predictions.npz',allow_pickle=False) as pred:
    assert len(pred.files)==18
    for (method,fold,tr,va),record,fit_record in zip(expected,report['fold_details'],audit['fits']):
        key=f'{method}_fold_{fold}';model=registry['models'][key]
        assert isinstance(model,modeling.FoldAwareXGB) and isinstance(model.core_,modeling.XGBClassifier)
        assert model.get_params()==params and model.weight_ratio_==1.0
        core=model.core_.get_params()
        assert all(core[field]==value for field,value in params.items() if field!='weight_mode')
        assert core['scale_pos_weight']==1.0 and core['tree_method']=='hist' and core['eval_metric']=='logloss'
        assert model.n_fit_samples_==len(tr) and model.n_features_in_==21
        assert list(model.feature_names_in_)==list(Xt.columns)==model.core_.get_booster().feature_names
        assert np.array_equal(model.fit_source_row_indices_,train_ids[tr])
        assert model.fit_label_sha256_==array_sha256(yt[tr])
        source=pred[key+'_source_ids'];truth=pred[key+'_y_true'];saved=pred[key+'_positive_probability']
        assert np.array_equal(source,train_ids[va]) and np.array_equal(truth,yt[va])
        fresh=model.predict_proba(Xt.iloc[va])[:,1]
        assert np.array_equal(fresh,saved)
        ap=float(average_precision_score(yt[va],fresh))
        overlap=int(np.intersect1d(groups[tr],groups[va]).size)
        if method=='group':assert overlap==0
        expected_record=dict(method=method,fold=fold,ap=ap,n_train=len(tr),n_valid=len(va),
            train_groups=int(np.unique(groups[tr]).size),valid_groups=int(np.unique(groups[va]).size),
            train_positive_count=int(yt[tr].sum()),valid_positive_count=int(yt[va].sum()),
            train_positive_prevalence=float(yt[tr].mean()),valid_positive_prevalence=float(yt[va].mean()),
            groups_cross_train_valid=overlap,train_source_indices_sha256=array_sha256(train_ids[tr]),
            valid_source_indices_sha256=array_sha256(train_ids[va]))
        assert record==expected_record
        assert fit_record['independent_ap']==ap and fit_record['fitted_source_indices_sha256']==array_sha256(train_ids[tr])
        rows.append(dict(analysis_scope=LABEL,**expected_record))
csv=pd.read_csv(OUT/'train_cv_fold_details.csv',float_precision='round_trip')
assert csv.to_dict(orient='records')==rows
for method,mean_key,std_key in [('stratified','stratified_cv_ap_mean','stratified_cv_ap_std'),('group','group_cv_ap_mean','group_cv_ap_std')]:
    aps=np.array([row['ap'] for row in rows if row['method']==method])
    assert report[mean_key]==float(aps.mean()) and report[std_key]==float(aps.std(ddof=0))
assert report['delta_ap_group_minus_stratified']==report['group_cv_ap_mean']-report['stratified_cv_ap_mean']
assert report['n_rows']==len(yt) and report['positive_prevalence']==float(yt.mean())
assert report['n_folds']==3 and report['std_ddof']==0
assert report['n_unique_feature_groups']==162300
for method,folds in plans.items():
    assert np.array_equal(np.sort(np.concatenate([train_ids[va] for tr,va in folds])),np.sort(train_ids))
    if method=='group':
        seen=[np.unique(groups[va]) for tr,va in folds]
        assert all(not np.intersect1d(seen[i],seen[j]).size for i in range(3) for j in range(i+1,3))
assert manifest['fits']==6 and manifest['primary_train_only_fitting_fold_construction_and_ap'] is True
assert all(manifest[field] is False for field in ['hyperparameter_tuning','feature_selection','threshold_selection','primary_model_selection','heldout_performance_measured','official_a4_a5_executed','outer_diagnostics_constructed','full_training_refit'])
assert not any(p.name.startswith(('test_','validation_','group_outer','shap_','lime_')) for p in OUT.iterdir())
assert sha256_file(manifest['dataset_path'])==CANONICAL_DATASET_SHA256
assert source_identity()['file_hashes']==identity['file_hashes']
write_json(QA/'independent_validation.json',dict(status='PASSED',analysis_scope=LABEL,run_id=manifest['run_id'],
    dataset_hash_verified=True,canonical_split_verified=True,source_and_environment_verified=True,
    frozen_estimator_verified=True,training_only_fit_identities_verified=True,fold_identities_verified=True,
    group_cv_overlap_zero=True,group_cv_validation_groups_disjoint=True,training_once_validation_coverage_verified=True,
    original_labels_preserved=True,fold_ap_recomputed_exactly=True,means_and_std_ddof0_verified=True,
    delta_sign_and_value_verified=True,artifact_hashes_verified=True,fitted_models=6,
    result_table=rows,group_minus_stratified_ap=report['delta_ap_group_minus_stratified']))
print('Independent training-only artifact, fold, model and AP validation: PASSED')
print(csv[['method','fold','ap','n_train','n_valid','train_positive_prevalence','valid_positive_prevalence','train_groups','valid_groups','groups_cross_train_valid']].to_string(index=False))
