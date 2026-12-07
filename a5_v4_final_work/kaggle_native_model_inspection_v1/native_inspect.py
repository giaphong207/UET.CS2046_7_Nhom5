"""Kaggle-only, isolated-network, validation-feature-only native export. No fit."""
import argparse, hashlib, io, json, os, pathlib, sys, zipfile

def sha(b): return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for name in ('m0-input','data','output'): p.add_argument('--'+name,required=True)
 a=p.parse_args(); root=pathlib.Path(a.output)
 if not pathlib.Path('/kaggle/input').is_dir() or not pathlib.Path('/kaggle/working').is_dir() or not root.resolve().is_relative_to(pathlib.Path('/kaggle/working')): raise RuntimeError('Kaggle-only output')
 # Run only in the fresh unshare network namespace created by the notebook.
 if not pathlib.Path('/sys/class/net').is_dir() or set(os.listdir('/sys/class/net'))!={'lo'}: raise RuntimeError('Network namespace not isolated')
 routes=pathlib.Path('/proc/net/route').read_text().splitlines()[1:]
 if routes: raise RuntimeError('Network routes present')
 # Input paths constrained to attached read-only mounts.
 for path in (a.m0_input,a.data):
  if not pathlib.Path(path).resolve().is_relative_to(pathlib.Path('/kaggle/input')): raise ValueError('Input outside Kaggle mounts')
 from m0_transport import recover_m0
 from verify_inputs import verify
 import numpy as np, pandas as pd, joblib
 from registry_contract import check_registry, guard_validation, ForbidFit
 from explanation_interfaces import PredictionAdapter
 from sklearn.pipeline import Pipeline
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 root.mkdir(mode=0o700,parents=False,exist_ok=False)
 m0=recover_m0(a.m0_input,root/'m0_recovered'); archive=m0/'original_dev.zip'; source=m0/'a4'; split=source/'shared_splits/shared_split_indices.npz'
 identity=verify(archive,m0/'A4_DEV_AUTHORIZATION.json',source,a.data,split)
 sys.path.insert(0,str(source/'src'))
 from diabetes_research.dev_v4 import environment
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel
 env=environment()
 if env['python']!='3.13.18' or env['lock_sha256']!='6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d': raise ValueError('Audited environment mismatch')
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'))
  val=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False)['validation'];saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False);guard_validation(saved['row_index'],val)
  cols=features['B3']; wanted=set(map(int,val)); X=pd.read_csv(a.data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in wanted); X.index=np.sort(val);X=X.loc[val,cols]
  # Trusted original hash and manifest are verified above, before this deserialization.
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));thresholds=check_registry(reg,features,selection,lock,manifest)
  result={}
  with ForbidFit((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)):
   for key in ('B3','A3-10'):
    model=reg['models'][key]; ordered=features[key];adapter=PredictionAdapter(model,cols,ordered,reduced=(key=='A3-10'))
    if not np.array_equal(model.classes_,[0,1]):raise ValueError('class order')
    pipeline=model.predict_proba(X)[:,1]; adapter_error=adapter.verify_pipeline(X,pipeline)
    saved_error=float(np.max(np.abs(pipeline-np.asarray(saved[key]))))
    if not np.allclose(pipeline,saved[key],rtol=0,atol=1e-7):raise ValueError('saved validation mismatch')
    core=model.named_steps['model'].core_
    path=root/(key+'_derived_xgboost.json');core.save_model(str(path))
    native=XGBClassifier();native.load_model(str(path));native_p=native.predict_proba(X.loc[:,ordered])[:,1]
    error=float(np.max(np.abs(native_p-pipeline)))
    if not np.allclose(native_p,pipeline,rtol=0,atol=1e-7):raise ValueError('native prediction mismatch')
    result[key]={'registry_key':'models['+key+']','derived_file':path.name,'derived_sha256':sha(path.read_bytes()),'derived_size_bytes':path.stat().st_size,'full_feature_order':cols,'model_feature_order':ordered,'selector_full_indices':[cols.index(c) for c in ordered],'class_order':[0,1],'positive_class':1,'frozen_applied_threshold':thresholds['applied'][key], 'pipeline_vs_saved_max_abs_error':saved_error,'adapter_vs_pipeline_max_abs_error':adapter_error,'native_vs_pipeline_max_abs_error':error,'absolute_tolerance':1e-7,'relative_tolerance':0}
 report={'status':'DERIVED_EXPORT_VERIFIED','description':'Derived native inspection files; not original registry and not replacements for complete pipelines. Native formats are not risk-free.','identity':identity,'environment':env,'validation_rows':len(val),'target_read':False,'held_out_observation_processed':False,'predictive_fit':False,'models':result}
 (root/'native_inspection_report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
 files=sorted(x for x in root.iterdir() if x.is_file());(root/'SHA256SUMS').write_text(''.join(sha(x.read_bytes())+'  '+x.name+'\n' for x in files))
 print('Derived export verified:',root)
if __name__=='__main__':main()
