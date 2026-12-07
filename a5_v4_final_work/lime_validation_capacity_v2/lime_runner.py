"""Capacity-only LIME, validation features and train reference. No predictive fitting."""
import argparse,datetime,io,json,os,pathlib,resource,subprocess,sys,time,zipfile
from lime_gate import approval_check,filehash
BINARY=['HighBP','HighChol','CholCheck','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity','Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','DiffWalk','Sex']
ORDINAL=['GenHlth','Age','Education','Income'];CONTINUOUS=['BMI','MentHlth','PhysHlth']
def sample_ids(train,val,test):
 import numpy as np
 sets=[np.asarray(x) for x in (train,val,test)]
 if any(x.ndim!=1 or x.dtype.kind not in 'iu' or len(np.unique(x))!=len(x) for x in sets) or any(np.intersect1d(sets[i],sets[j]).size for i in range(3) for j in range(i)):raise ValueError('invalid splits')
 return np.sort(np.random.default_rng(42).choice(np.sort(sets[1]),8,replace=False))
def feature_rows(path,columns,ids):
 import numpy as np,pandas as pd
 if 'Diabetes_binary' in columns or len(set(columns))!=len(columns):raise PermissionError('target column forbidden')
 wanted=set(map(int,ids));x=pd.read_csv(path,usecols=columns,skiprows=lambda i:i>0 and i-1 not in wanted)
 if len(x)!=len(ids):raise ValueError('missing rows')
 x.index=np.sort(ids);return x.loc[ids,columns]
def feature_types(features):
 if len(set(features))!=len(features) or any(x not in BINARY+ORDINAL+CONTINUOUS for x in features):raise ValueError('invalid feature set')
 return [i for i,x in enumerate(features) if x in BINARY+ORDINAL]
def worker(a):
 import numpy as np,joblib
 from lime.lime_tabular import LimeTabularExplainer
 from verify_inputs import verify
 from explanation_interfaces import PredictionAdapter
 from registry_contract import check_registry
 from scoped_fit_guard import ScopedFitGuard
 from sklearn.pipeline import Pipeline
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 sys.path.insert(0,str(pathlib.Path(a.a4).resolve()/'src'))
 from diabetes_research.dev_v4 import environment
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel
 identity=verify(a.archive,a.auth,a.a4,a.data,a.split);env=environment()
 with zipfile.ZipFile(a.archive) as z:
  features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'));manifest=json.loads(z.read('manifest.json'))
  sp=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False);train=sp['train'];val=sp['validation'];ids=sample_ids(train,val,sp['test'])
  saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False)
  if not np.array_equal(saved['row_index'],val):raise ValueError('validation IDs mismatch')
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));check_registry(reg,features,selection,lock,manifest)
  adapter=PredictionAdapter(reg['models'][a.model],features['B3'],features[a.model],reduced=a.model=='A3-10')
  X=feature_rows(a.data,features['B3'],ids);T=feature_rows(a.data,features['B3'],train);expected=np.asarray(saved[a.model])[[{int(x):i for i,x in enumerate(val)}[int(x)] for x in ids]]
  if not np.array_equal(adapter.positive(X.loc[:,adapter.features]),expected):raise ValueError('validation identity mismatch')
  adapter.verify_pipeline(X,expected)
 ref=T.loc[:,adapter.features].to_numpy(dtype=float);cat=feature_types(adapter.features);out=[]
 for row in ids:
  with ScopedFitGuard((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier),StandardScaler,LimeTabularExplainer,ref):
   calls={'rows':0,'calls':0}
   def predict(x):
    calls['rows']+=len(x);calls['calls']+=1;return adapter.lime(x)
   init=time.perf_counter();explainer=LimeTabularExplainer(ref,feature_names=adapter.features,categorical_features=cat,mode='classification',class_names=['0','1'],discretize_continuous=True,discretizer='quartile',feature_selection='auto',random_state=42);init=time.perf_counter()-init
   start=time.perf_counter();ex=explainer.explain_instance(X.loc[row,adapter.features].to_numpy(dtype=float),predict,labels=(1,),num_features=min(10,len(adapter.features)),num_samples=5000,distance_metric='euclidean');elapsed=time.perf_counter()-start
   fidelity=float(ex.score)
   out.append({'row_id':int(row),'initialization_seconds':init,'explanation_seconds':elapsed,'prediction_rows':calls['rows'],'prediction_calls':calls['calls'],'prediction_rows_per_second':calls['rows']/elapsed,'weighted_r2':fidelity if np.isfinite(fidelity) else None,'fidelity_status':'FINITE' if np.isfinite(fidelity) else 'NONFINITE','contributions':[(int(k),float(v)) for k,v in ex.as_map()[1]]})
 dest=pathlib.Path(a.output);dest.mkdir(parents=True,exist_ok=False)
 report={'model':a.model,'scope':'CAPACITY_PROBES_ONLY','row_ids':ids.tolist(),'training_count':len(train),'feature_names':adapter.features,'categorical_indices':cat,'cases':out,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'peak_rss_method':'isolated Linux process, includes loading and explainer','identity':identity,'environment':env,'num_samples':5000}
 (dest/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser();[p.add_argument('--'+x,required=True) for x in ('protocol','approval','archive','auth','a4','data','split','output')];p.add_argument('--models',nargs='+',default=['B3','A3-10']);p.add_argument('--worker',action='store_true');p.add_argument('--model');a=p.parse_args();approval_check(a.protocol,a.approval,a.models)
 if a.worker:
  if a.model not in a.models:raise PermissionError('model outside scope')
  worker(a);return
 dest=pathlib.Path(a.output);dest.mkdir(exist_ok=False);import shutil
 shutil.copyfile(a.protocol,dest/'lime_protocol.json');shutil.copyfile(a.approval,dest/'lime_approval.json');shutil.copyfile(a.split,dest/'canonical_split.npz')
 for model in a.models:
  cmd=[sys.executable,'-B',__file__,'--worker','--protocol',a.protocol,'--approval',a.approval,'--archive',a.archive,'--auth',a.auth,'--a4',a.a4,'--data',a.data,'--split',a.split,'--output',str(dest/model),'--models',*a.models,'--model',model]
  t=time.perf_counter();r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);elapsed=time.perf_counter()-t;(dest/(model+'.log')).write_text(r.stdout)
  if r.returncode:raise RuntimeError('worker failed; retain partial output')
  report=json.loads((dest/model/'results.json').read_text());report['process_wall_seconds']=elapsed;report['cold_start_other_seconds']=max(0.,elapsed-sum(x['initialization_seconds']+x['explanation_seconds'] for x in report['cases']));(dest/model/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 storage=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file());(dest/'storage_observation.json').write_text(json.dumps({'output_bytes_before_storage_record_and_environment':storage,'note':'Measured bytes; full evidence size includes environment and inventory.'},indent=2)+'\n')
 print('LIME capacity probes finished; independent verification and custody export required')
if __name__=='__main__':main()
