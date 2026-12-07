"""Real-model validation-only study, gated by a human review record."""
import argparse,csv,datetime,hashlib,io,json,os,pathlib,platform,resource,subprocess,sys,time,zipfile
from benchmark_transport import approval_check,filehash

def sample_ids(train,val,test,*,n_eval=20,n_background=100,seed=42):
 import numpy as np
 sets=[]
 for x in (train,val,test):
  a=np.asarray(x)
  if a.ndim!=1 or a.dtype.kind not in 'iu' or len(np.unique(a))!=len(a) or np.any(a<0):raise ValueError('invalid split IDs')
  sets.append(a)
 if any(np.intersect1d(sets[i],sets[j]).size for i in range(3) for j in range(i)):raise ValueError('split overlap')
 if len(val)<n_eval or len(train)<n_background:raise ValueError('insufficient split')
 rng=np.random.default_rng(seed)
 return np.sort(rng.choice(np.sort(val),n_eval,replace=False)),np.sort(rng.choice(np.sort(train),n_background,replace=False))

def features_only(data,columns,ids):
 import numpy as np,pandas as pd
 if 'Diabetes_binary' in columns or len(set(columns))!=len(columns):raise PermissionError('target or duplicate feature requested')
 ids=np.asarray(ids);wanted=set(map(int,ids)); ordered=np.sort(ids)
 # skiprows is evaluated before parsing observations; only selected IDs are passed to parser.
 x=pd.read_csv(data,usecols=list(columns),skiprows=lambda n:n>0 and n-1 not in wanted)
 if len(x)!=len(ids):raise ValueError('missing feature rows')
 x.index=ordered
 return x.loc[ids,list(columns)]

def load_context(args,model_id):
 import numpy as np, joblib
 from verify_inputs import verify
 from explanation_interfaces import PredictionAdapter
 from registry_contract import check_registry,ForbidFit
 ident=verify(args.archive,args.auth,args.a4,args.data,args.split)
 sys.path.insert(0,str(pathlib.Path(args.a4).resolve()/'src'))
 from diabetes_research.dev_v4 import environment
 env=environment()
 with zipfile.ZipFile(args.archive) as z:
  feat=json.loads(z.read('feature_sets.json'));sel=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'));manifest=json.loads(z.read('manifest.json'))
  sp=np.load(io.BytesIO(z.read('split_indices.npz')),allow_pickle=False);ev,bg=sample_ids(sp['train'],sp['validation'],sp['test'])
  saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False);val=sp['validation'];
  if not np.array_equal(saved['row_index'],val):raise ValueError('saved validation ID mismatch')
  pos={int(v):i for i,v in enumerate(val)}
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));check_registry(reg,feat,sel,lock,manifest)
  if reg['aliases']!={'FINAL':'B3','REDUCED':'A3-10','A2':'A1'}:raise ValueError('alias mismatch')
  full=feat['B3'];X=features_only(args.data,full,ev);B=features_only(args.data,full,bg)
  model=reg['models'][model_id];adapter=PredictionAdapter(model,full,feat[model_id],reduced=model_id=='A3-10')
  p=adapter.positive(X.loc[:,adapter.features]);adapter.verify_pipeline(X,p)
  original=np.asarray(saved[model_id])[[pos[int(i)] for i in ev]]
  if not np.array_equal(p,original):raise ValueError('saved validation probability mismatch')
 return adapter,X,B,ev,bg,ident,env

def pinned_shap():
 import shap
 from shap.explainers import _permutation
 from shap.utils import _masked_model
 if shap.__version__!='0.54.1' or filehash(_permutation.__file__)!='0335c1878dead19e07c3c7de87a7feb0deedf618696a29437d7a69db87e34f8f' or filehash(_masked_model.__file__)!='f0d5fd1bdb771bf73614ae96c4910272ca457875a0dfa0274973ddfcfcf62713':raise RuntimeError('unverified SHAP implementation semantics')
 return shap

def run_worker(args):
 import numpy as np
 from shap.utils._masked_model import MaskedModel
 from registry_contract import ForbidFit
 from sklearn.pipeline import Pipeline
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 sys.path.insert(0,str(pathlib.Path(args.a4).resolve()/'src'))
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel
 start=time.perf_counter();shap=pinned_shap()
 with ForbidFit((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)):
  adapter,X,B,ev,bg,identity,environment=load_context(args,args.model)
  xs=X.loc[:,adapter.features].to_numpy(dtype=float);background=B.loc[:,adapter.features].to_numpy(dtype=float)
  count={'calls':0,'rows':0}
  def predict(x):
   count['calls']+=1;count['rows']+=len(x);return adapter.positive(x)
  masker=shap.maskers.Independent(background,max_samples=100)
  # Independent warmup has its own explainer/seed, leaving measured RNG state reproducible.
  warm_start=time.perf_counter();warm=shap.PermutationExplainer(predict,masker,seed=991)
  n=int(len(MaskedModel(warm.model,masker,warm.link,warm.linearize_link,xs[0]).varying_inputs()))
  if not n:raise ValueError('zero varying features')
  warm(xs[:1],max_evals=2*n+1,batch_size=20,silent=True)
  warm_seconds=time.perf_counter()-warm_start;count={'calls':0,'rows':0}
  explainer=shap.PermutationExplainer(predict,masker,seed=args.seed)
  values=[];bases=[];vary=[];maxeval=[];t=time.perf_counter()
  for x in xs:
   n=int(len(MaskedModel(explainer.model,masker,explainer.link,explainer.linearize_link,x).varying_inputs()))
   if not n:raise ValueError('zero varying features')
   budget=args.budget*(2*n+1)
   exp=explainer(x[None,:],max_evals=budget,batch_size=20,silent=True)
   values.append(np.asarray(exp.values)[0]);bases.append(float(np.asarray(exp.base_values).reshape(-1)[0]));vary.append(n);maxeval.append(budget)
  elapsed=time.perf_counter()-t;calls=count.copy();pred=adapter.positive(X.loc[:,adapter.features]);values=np.asarray(values);bases=np.asarray(bases);residual=values.sum(axis=1)+bases-pred
  if not np.isfinite(values).all() or not np.allclose(residual,0,rtol=0,atol=1e-5):raise ValueError('SHAP additivity failed')
  out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=False)
  np.savez_compressed(out/'arrays.npz',values=values,base_values=bases,predictions=pred,residuals=residual,evaluation_ids=ev,background_ids=bg,features=np.asarray(adapter.features,dtype='U'),varying_features=np.asarray(vary),max_evals=np.asarray(maxeval),effective_permutations=np.full(len(ev),args.budget))
  meta={'model':args.model,'budget':args.budget,'seed':args.seed,'identity':identity,'environment':environment,'cold_start_seconds':time.perf_counter()-start,'warmup_seconds':warm_seconds,'measured_seconds':elapsed,'prediction_calls':calls['calls'],'prediction_rows':calls['rows'],'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'peak_rss_method':'isolated Linux worker process ru_maxrss, includes setup and warmup','shap_version':shap.__version__,'feature_order':adapter.features}
  (out/'metadata.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')

def main():
 p=argparse.ArgumentParser();[p.add_argument('--'+x,required=True) for x in ('protocol','approval','archive','auth','a4','data','split','output')]
 p.add_argument('--models',nargs='+',default=['B3','A3-10']);p.add_argument('--worker',action='store_true');p.add_argument('--model');p.add_argument('--budget',type=int);p.add_argument('--seed',type=int);args=p.parse_args()
 protocol,approval=approval_check(args.protocol,args.approval,models=args.models)
 if args.worker:
  if args.model not in args.models or args.budget not in protocol['budgets'] or args.seed not in protocol['seeds']:raise PermissionError('worker outside approved scope')
  run_worker(args);return
 import numpy as np
 from benchmark_metrics import summary
 out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=False)
 import shutil
 shutil.copyfile(args.protocol,out/'benchmark_protocol.json');shutil.copyfile(args.approval,out/'benchmark_approval.json')
 source_manifest=json.loads((pathlib.Path(__file__).resolve().parent/'qa_manifest.json').read_text())
 source_files=source_manifest['files']
 if any(filehash(pathlib.Path(__file__).resolve().parent/n)!=h for n,h in source_files.items()):raise ValueError('runtime source mismatch')
 (out/'run_identity.json').write_text(json.dumps({'source_files':source_files,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_id':out.name,'python':sys.version,'platform':platform.platform(),'models':args.models,'protocol_sha256':filehash(args.protocol),'approval_sha256':filehash(args.approval)},indent=2)+'\n')
 for model in args.models:
  arrays={};meta=[];features=None
  for budget in protocol['budgets']:
   for seed in protocol['seeds']:
    dest=out/model/('%02d_%02d'%(budget,seed));dest.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-B',__file__,'--worker','--protocol',args.protocol,'--approval',args.approval,'--archive',args.archive,'--auth',args.auth,'--a4',args.a4,'--data',args.data,'--split',args.split,'--output',str(dest),'--models',*args.models,'--model',model,'--budget',str(budget),'--seed',str(seed)]
    process_started=time.perf_counter();result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);process_wall=time.perf_counter()-process_started;(out/model/('%02d_%02d.log'%(budget,seed))).write_text(result.stdout)
    if result.returncode:raise RuntimeError('worker failed; partial evidence retained: '+str(dest))
    with np.load(dest/'arrays.npz',allow_pickle=False) as a:
     arrays[(budget,seed)]=a['values'];f=a['features'].tolist()
     if features is not None and f!=features:raise ValueError('feature order changed')
     features=f
    worker_meta=json.loads((dest/'metadata.json').read_text());worker_meta['process_wall_seconds']=process_wall;worker_meta['cold_start_excluding_warmup_and_measurement_seconds']=max(0.,process_wall-worker_meta['warmup_seconds']-worker_meta['measured_seconds']);(dest/'metadata.json').write_text(json.dumps(worker_meta,indent=2,sort_keys=True)+'\n');meta.append(worker_meta)
  s=summary(arrays,features);limits=approval.get('capacity_limits')
  # Explicitly qualified scaling based on 20 rows per worker; does not include LIME or I/O.
  estimates={str(b):{'seconds_for_500_plus_local_cases':{str(k):float(max(m['measured_seconds'] for m in meta if m['budget']==b)*(500+k)/20) for k in protocol['local_case_scenarios']},'rows_per_second_min':float(min(20/m['measured_seconds'] for m in meta if m['budget']==b)),'prediction_rows_per_second_min':float(min(m['prediction_rows']/m['measured_seconds'] for m in meta if m['budget']==b)),'peak_worker_rss_bytes':max(m['peak_rss_bytes'] for m in meta if m['budget']==b)} for b in protocol['budgets']}
  # SHAP timing alone cannot establish overall capacity or the required 20% reserve.
  s['capacity_decision']='CAPACITY_DECISION_PENDING'
  s['selection_decision']='HUMAN_REVIEW_REQUIRED';s['capacity_estimates']=estimates;s['capacity_qualification']='linear extrapolation of measured validation rows only; excludes LIME, setup, I/O and hardware variability; local budgets are scenarios, not approved cases'
  (out/model/'summary.json').write_text(json.dumps(s,indent=2,sort_keys=True,allow_nan=False)+'\n')
  with (out/model/'feature_rankings.csv').open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=['budget','seed','rank','feature','mean_abs_shap']);w.writeheader()
   for v in s['per_run']:
    for i,feature in enumerate(v['ranking'],1):w.writerow({'budget':v['budget'],'seed':v['seed'],'rank':i,'feature':feature,'mean_abs_shap':v['importance'][features.index(feature)]})
 # Cross-model rule and aggregate workload are descriptive; approval remains human.
 summaries={m:json.loads((out/m/'summary.json').read_text()) for m in args.models}
 decision={'models':args.models,'strict_stability_pass_both':all(q['top5_set_equal_4_vs_16'] and q['ordered_top10_equal_4_vs_16'] for q in summaries.values()),'per_model':{m:{'top5_set_equal_4_vs_16':q['top5_set_equal_4_vs_16'],'ordered_top10_equal_4_vs_16':q['ordered_top10_equal_4_vs_16']} for m,q in summaries.items()},'capacity_decision':'CAPACITY_DECISION_PENDING','selection_decision':'HUMAN_REVIEW_REQUIRED','reserve_fraction':0.2,'lime_perturbations_up_to_total':2*8*5000,'lime_runtime':'UNMEASURED','shap_seconds_500_plus_8_two_models':{str(b):sum(summaries[m]['capacity_estimates'][str(b)]['seconds_for_500_plus_local_cases']['8'] for m in args.models) for b in protocol['budgets']},'qualification':'sum of per-model worst-seed linear extrapolations; excludes LIME, production setup, I/O and runtime variability; no capacity acceptance'}
 (out/'benchmark_decision.json').write_text(json.dumps(decision,indent=2,sort_keys=True)+'\n')
 # Inventory/COMPLETE are created by the independent finalizer after copying environment evidence.
if __name__=='__main__':main()
