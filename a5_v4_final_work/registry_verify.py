"""Registry replay in exact audited environment; reads validation features only."""
import argparse,io,json,pathlib,sys,zipfile,datetime
from verify_inputs import verify,filehash

def run(archive,auth,source,data,split,output):
 evidence=verify(archive,auth,source,data,split)
 sys.path.insert(0,str(pathlib.Path(source).resolve()/'src'))
 from diabetes_research.dev_v4 import environment
 from diabetes_research.modeling import model_configuration, FoldAwareXGB, ExactTopKSelectFromModel
 import numpy as np,pandas as pd,joblib
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 env=environment() # validates exact distribution profile before deserialization
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('manifest.json')); features=json.loads(z.read('feature_sets.json')); selection=json.loads(z.read('selection.json'))
  split_npz=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False); val=split_npz['validation']
  saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False)
  if not np.array_equal(saved['row_index'],val) or len(np.unique(val))!=len(val): raise ValueError('validation identity mismatch')
  # Read only the requested validation feature rows; never parse the target or test rows.
  wanted=set(map(int,val)); cols=features['B3']; X=pd.read_csv(data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in wanted)
  X.index=np.sort(val); X=X.loc[val,cols]
  registry=joblib.load(io.BytesIO(z.read('fitted_models.joblib')))
  models=registry['models']; aliases=registry['aliases']
  if aliases!={'FINAL':'B3','REDUCED':'A3-10','A2':'A1'} or models['A1'] is not models['A2']: raise ValueError('alias mismatch')
  if registry['feature_sets']!=features or registry['selection']!=selection: raise ValueError('registry contract mismatch')
  config=model_configuration(models)
  config['B3_native_xgboost']=models['B3'].named_steps['model'].core_.get_xgb_params()
  config['A1_native_xgboost']=models['A1'].named_steps['model'].core_.get_xgb_params()
  if config!=manifest['model_configurations']: raise ValueError('estimator configuration mismatch')
  for name,model in models.items():
   if hasattr(model,'feature_names_in_') and list(model.feature_names_in_)!=cols: raise ValueError('input feature order mismatch: '+name)
   if name.startswith('A3-'):
    selected=list(np.asarray(cols)[model.named_steps['selection'].get_support()])
    if selected!=features[name]: raise ValueError('selected feature mismatch: '+name)
  # Block fit at every estimator class reached by these pipelines.
  def blocked(*a,**k): raise RuntimeError('fit forbidden in registry verification')
  for cls in (Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier): cls.fit=blocked
  diffs={}
  for name,model in models.items():
   p=model.predict_proba(X)[:,1]; delta=float(np.max(np.abs(p-saved[name])))
   if not np.allclose(p,saved[name],rtol=0,atol=1e-7): raise ValueError('validation prediction mismatch: '+name+' '+str(delta))
   diffs[name]=delta
  if not np.array_equal(saved['A1'],saved['A2']): raise ValueError('saved aliases differ')
 evidence.update(status='REGISTRY_VERIFICATION_PASSED',verified_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,validation_rows=len(val),max_absolute_differences=diffs,numerical_policy={'rtol':0,'atol':1e-7,'reason':'Absolute tolerance allows one float32 rounding unit for probabilities in [0,1]; report maxima, no relative tolerance.'},registry_deserialized=True,fit_calls_allowed=False,held_out_accessed=False)
 out=pathlib.Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('x') as f: json.dump(evidence,f,indent=2,sort_keys=True);f.write('\n')
 return evidence
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument('--'+x,required=True) for x in ('archive','auth','source','data','split','output')];a=p.parse_args();print(json.dumps(run(a.archive,a.auth,a.source,a.data,a.split,a.output),indent=2))
