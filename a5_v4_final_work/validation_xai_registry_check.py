"""Validation-only fitted-registry adapter check. Never reads target or held-out rows."""
import argparse,datetime,io,json,pathlib,sys,zipfile
from verify_inputs import verify
from explanation_interfaces import PredictionAdapter

def run(archive,auth,source,data,split,output):
 identity=verify(archive,auth,source,data,split)
 sys.path.insert(0,str(pathlib.Path(source).resolve()/'src'))
 sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'kaggle_registry_revised/src'))
 from diabetes_research.dev_v4 import environment
 env=environment()
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel
 from registry_contract import check_registry,guard_validation,ForbidFit,compare
 import numpy as np,pandas as pd,joblib
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 with zipfile.ZipFile(archive) as z:
  manifest=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'))
  val=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False)['validation'];saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False);guard_validation(saved['row_index'],val)
  # Only validation feature rows are parsed; target is never requested.
  cols=features['B3'];wanted=set(map(int,val));X=pd.read_csv(data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in wanted);X.index=np.sort(val);X=X.loc[val,cols]
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));thresholds=check_registry(reg,features,selection,lock,manifest);models=reg['models'];results={}
  if reg['aliases']!={'FINAL':'B3','REDUCED':'A3-10','A2':'A1'}:raise ValueError('alias mismatch')
  with ForbidFit((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)):
   for alias,model_id in [('FINAL','B3'),('REDUCED','A3-10')]:
    model=models[model_id]
    if not np.array_equal(model.classes_,[0,1]):raise ValueError('positive class mismatch')
    pipeline=model.predict_proba(X)[:,1]; comparison=compare(pipeline,saved[model_id])
    adapter=PredictionAdapter(model,cols,features[model_id],reduced=alias=='REDUCED');delta=adapter.verify_pipeline(X,pipeline)
    results[alias]={'model':model_id,'class_order':[0,1],'features':features[model_id],'adapter_max_difference':delta,'validation_comparison':comparison,'applied_threshold':thresholds['applied'][model_id]}
 report={'status':'VALIDATION_ADAPTERS_PASSED','verified_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'identity':identity,'environment':env,'validation_rows':len(val),'results':results,'fit_calls_allowed':False,'held_out_accessed':False,'target_read':False,'explanations_run':False}
 with pathlib.Path(output).open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument('--'+n,required=True) for n in ('archive','auth','source','data','split','output')];a=p.parse_args();print(json.dumps(run(a.archive,a.auth,a.source,a.data,a.split,a.output),indent=2))
