"""Integrity-gated validation-only registry verification; no fitting or test inference."""
import argparse,io,json,pathlib,sys,zipfile,datetime
from verify_inputs import verify
from registry_contract import check_registry,guard_validation,compare,ForbidFit

def run(archive,auth,source,data,split,output):
 evidence=verify(archive,auth,source,data,split)
 sys.path.insert(0,str(pathlib.Path(source).resolve()/'src'))
 from diabetes_research.dev_v4 import environment
 env=environment() # exact 48 + project, Linux x86_64, Python and lock before deserialization
 from diabetes_research.modeling import model_configuration,FoldAwareXGB,ExactTopKSelectFromModel
 import numpy as np,pandas as pd,joblib
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'))
  val=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False)['validation'];saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False)
  guard_validation(saved['row_index'],val)
  wanted=set(map(int,val));cols=features['B3']
  X=pd.read_csv(data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in wanted)
  X.index=np.sort(val);X=X.loc[val,cols]
  registry=joblib.load(io.BytesIO(z.read('fitted_models.joblib')))
  thresholds=check_registry(registry,features,selection,lock,manifest);models=registry['models']
  config=model_configuration(models)
  for name in ('A1','B3'):config[name+'_native_xgboost']=models[name].named_steps['model'].core_.get_xgb_params()
  if config!=manifest['model_configurations']:raise ValueError('estimator settings mismatch')
  if not np.array_equal(saved['A1'],saved['A2']):raise ValueError('saved alias probabilities differ')
  reports={};prob={}
  with ForbidFit((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)):
   for name,model in models.items():
    prob[name]=model.predict_proba(X)[:,1];reports[name]=compare(prob[name],saved[name])
  if not np.array_equal(prob['A1'],prob['A2']):raise ValueError('replayed alias probabilities differ')
 evidence.update(status='REGISTRY_VERIFICATION_PASSED',verified_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),environment=env,validation_rows=len(val),probability_comparisons=reports,thresholds=thresholds,features=features,numerical_policy={'rtol':0,'atol':1e-7,'reason':'Approximately one float32 ULP near 1.0 (2^-23); fixed a priori as a pragmatic replay tolerance, not a proof of numerical equivalence. Team acceptance required; do not relax after mismatch.','team_acceptance':'PENDING'},registry_deserialized=True,held_out_accessed=False,fit_calls_allowed=False)
 out=pathlib.Path(output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('x') as f:json.dump(evidence,f,indent=2,sort_keys=True);f.write('\n')
 return evidence
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument('--'+x,required=True) for x in ('archive','auth','source','data','split','output')];a=p.parse_args();print(json.dumps(run(a.archive,a.auth,a.source,a.data,a.split,a.output),indent=2))
