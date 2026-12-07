"""A5 V4 FINAL: one gated inference and paired evaluation. No model fitting."""
import argparse,csv,datetime,hashlib,io,json,pathlib,resource,sys,time,zipfile
import numpy as np
from a5_core import metrics,paired_bootstrap,PAIRS
from verify_inputs import verify,filehash
from close_m0 import evidence_inventory,INVENTORY_SHA
from explanation_interfaces import policy_digest,require_explanation_policy
ROOT=pathlib.Path(__file__).resolve().parent
M0_REPORT='35cbba20d9a7617d07703ab5ee07e96964dbdd6f644f3ead4430b19c3bea3ea7'
PAIRS_EXPECTED=['B2_minus_B1','B3_minus_B1','A1_minus_B3','REDUCED_minus_A2','FINAL_minus_B3']
EXPECTED_MODELS={'B0','B1','B2','B3','A1','A2','A3-5','A3-10','A3-15','A3-21'}

def require(condition,message):
 if not condition:raise ValueError(message)
def acceptance(path):
 a=json.loads(pathlib.Path(path).read_text())
 require(a.get('status')=='ACCEPTED' and all(a.get(k) for k in ('reviewer','accepted_at','reference')),'team acceptance missing')
 for k in ('interactive_dev_provenance','m0_numerical_policy','unified_abc_contract','bootstrap_contract'):
  require(a.get(k) is True,'team acceptance missing: '+k)
 return a

def subject(dev,auth,source,data,split,evidence,team):
 # These checks do not parse held-out outcomes or deserialize models.
 identity=verify(dev,auth,source,data,split); inv=evidence_inventory(evidence)
 require(inv.get('registry_verification_report.json')==M0_REPORT,'M0 report identity mismatch')
 report=json.loads((pathlib.Path(evidence)/'registry_verification_report.json').read_text())
 for k in ('archive_sha256','manifest_sha256','authorization_sha256','source_sha256','dataset_sha256','split_sha256','selection_lock_sha256','registry_sha256'):
  require(report[k]==identity[k],'M0 binding mismatch: '+k)
 require(report['status']=='REGISTRY_VERIFICATION_PASSED' and report['registry_deserialized'] is True and report['held_out_accessed'] is False and report['fit_calls_allowed'] is False,'M0 report invalid')
 team_record=acceptance(team);require_explanation_policy(team_record,policy_digest())
 with zipfile.ZipFile(dev) as z:
  manifest=json.loads(z.read('manifest.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'))
 require(selection==lock['selection'] and selection['final_model']=='B3' and selection['reduced_model']=='A3-10','selection lock invalid')
 require(selection['thresholds']==manifest['thresholds'] and [x['id'] for x in selection['bootstrap_pairs']]==PAIRS_EXPECTED and [x[0] for x in PAIRS]==PAIRS_EXPECTED,'thresholds or bootstrap contract mismatch')
 source_files=('final_consumer.py','a5_core.py','verify_inputs.py','close_m0.py','kaggle_registry_revised/src/registry_contract.py','explanation_interfaces.py','explanation_runner.py')
 return {'schema':'A5_V4_FINAL_SUBJECT_1','scope':'UNIFIED_A5_V4_FINAL','inputs':identity,'m0_inventory_sha256':INVENTORY_SHA,'m0_report_sha256':M0_REPORT,'team_acceptance_sha256':filehash(team),'unified_evaluation_contract_sha256':filehash(ROOT/'A5_V4_FINAL_CONSUMER_CONTRACT.md'),'source_sha256':{n:filehash(ROOT/n) for n in source_files},'bootstrap':{'attempts':1000,'seed':42,'interval':'95_percentile_linear','excluded':'single_class_without_replacement','comparisons':PAIRS_EXPECTED},'xai_policy_sha256':policy_digest(),'explanations':'FINAL_AND_REDUCED_PER_ACCEPTED_POLICY'}

def require_final_approval(path,expected):
 if not path or not pathlib.Path(path).is_file():raise PermissionError('FINAL authorization missing')
 a=json.loads(pathlib.Path(path).read_text())
 if a.get('status')!='APPROVED' or a.get('scope')!='UNIFIED_A5_V4_FINAL' or a.get('subject')!=expected or not all(isinstance(a.get(k),str) and a[k].strip() for k in ('approver','approved_at','reference')) or a.get('decisions_approved') is not True:raise PermissionError('FINAL authorization invalid or subject mismatch')
 return a

def validate_rows(ids,frame_ids,y):
 ids=np.asarray(ids); frame_ids=np.asarray(frame_ids);y=np.asarray(y)
 require(ids.ndim==1 and len(ids)>0 and len(np.unique(ids))==len(ids) and np.array_equal(ids,frame_ids) and len(y)==len(ids),'prediction row identity mismatch')
 require(set(np.unique(y))=={0,1},'evaluation labels must contain both classes')

def export_evaluation(out,ids,y,prob,thresholds,reference,metadata,attempts=1000,seed=42,xai_callback=None):
 started=time.perf_counter();out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);ids=np.asarray(ids);y=np.asarray(y)
 keys=sorted(EXPECTED_MODELS|{'FINAL','REDUCED'})
 require(set(prob)==set(keys),'prediction keys mismatch')
 require(np.array_equal(prob['A1'],prob['A2']) and np.array_equal(prob['FINAL'],prob['B3']) and np.array_equal(prob['REDUCED'],prob['A3-10']),'alias prediction mismatch')
 require(thresholds['A1']==.5 and thresholds['FINAL']==thresholds['B3'] and thresholds['REDUCED']==thresholds['A3-10'],'threshold semantics mismatch')
 for key in keys:
  p=np.asarray(prob[key]);require(len(p)==len(ids) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'invalid predictions: '+key)
 np.savez_compressed(out/'test_predictions.npz',row_index=ids,y_true=y,**prob)
 for name,th in [('test_metrics.csv',thresholds),('test_reference_metrics.csv',{k:.5 for k in keys})]:
  rows=[{'model':k,**metrics(y,prob[k],ids,th[k])} for k in keys]
  with (out/name).open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 comparisons,draws,valid=paired_bootstrap(y,prob,ids,attempts=attempts,seed=seed)
 with (out/'bootstrap_comparisons.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
 np.savez_compressed(out/'bootstrap_draws.npz',row_index=ids,indices=draws,valid=valid,seed=np.array(seed),attempted=np.array(attempts))
 def write(n,value):
  with (out/n).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
 write('final_model_registry_reference.json',reference)
 if xai_callback is not None:
  xai_result=xai_callback(out/'xai')
  require(xai_result.get('status')=='COMPLETED','XAI incomplete')
  require_xai_artifacts(out)
  metadata=dict(metadata,xai=xai_result)
 metadata=dict(metadata,export_computation_seconds=time.perf_counter()-started,max_rss_platform_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 # A manifest is only valid with a verified matching inventory. Remove both if
 # finalization raises, so ordinary failures cannot leave a complete claim.
 metadata=dict(metadata,status='COMPLETE')
 try:
  write('final_manifest.json',metadata)
  inv={p.relative_to(out).as_posix():filehash(p) for p in sorted(out.rglob('*')) if p.is_file()}
  with (out/'SHA256SUMS').open('x') as f:
   for n,h in inv.items():f.write(h+'  '+n+'\n')
  verify_output(out)
 except BaseException:
  (out/'SHA256SUMS').unlink(missing_ok=True)
  (out/'final_manifest.json').unlink(missing_ok=True)
  raise
 return {'directory':str(out),'inventory_sha256':filehash(out/'SHA256SUMS')}

def require_xai_artifacts(out):
 out=pathlib.Path(out);needed={'xai/sampling.json'}
 for target in ('FINAL','REDUCED'):
  needed.update('xai/'+target+'/'+n for n in ('cases.json','adapter_verification.json','shap/shap_values.npz','shap/shap_global_importance.csv','shap/shap_metadata.json','shap/shap_beeswarm.png','shap/shap_beeswarm.pdf','shap/shap_bar.png','shap/shap_bar.pdf','lime/lime_contributions.csv','lime/lime_metadata.json'))
 require(all((out/n).is_file() and not (out/n).is_symlink() for n in needed),'XAI output incomplete')
 for target in ('FINAL','REDUCED'):
  cases=json.loads((out/'xai'/target/'cases.json').read_text())
  for category,item in cases.items():
   if item['row_id'] is not None:
    for base in (out/'xai'/target/'shap'/('shap_waterfall_'+category),out/'xai'/target/'lime'/('lime_'+category)):
     require(all(pathlib.Path(str(base)+ext).is_file() for ext in ('.png','.pdf')),'XAI local plots incomplete')
 return True

def verify_output(out):
 out=pathlib.Path(out);entries={}
 for line in (out/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);q=pathlib.PurePosixPath(n);require(n not in entries and not q.is_absolute() and '..' not in q.parts,'invalid inventory');entries[n]=h
 required={'test_predictions.npz','test_metrics.csv','test_reference_metrics.csv','bootstrap_comparisons.csv','bootstrap_draws.npz','final_model_registry_reference.json','final_manifest.json'}
 require(required.issubset(entries) and set(entries)=={p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() and p!=out/'SHA256SUMS'},'output membership mismatch')
 manifest=json.loads((out/'final_manifest.json').read_text())
 if 'xai' in manifest:
  needed={'xai/sampling.json'}
  for target in ('FINAL','REDUCED'):
   needed.update('xai/'+target+'/'+n for n in ('cases.json','adapter_verification.json','shap/shap_values.npz','shap/shap_global_importance.csv','shap/shap_metadata.json','shap/shap_beeswarm.png','shap/shap_beeswarm.pdf','shap/shap_bar.png','shap/shap_bar.pdf','lime/lime_contributions.csv','lime/lime_metadata.json'))
  require(manifest['xai'].get('status')=='COMPLETED' and needed.issubset(entries),'XAI output incomplete')
 for n,h in entries.items():require(not (out/n).is_symlink() and filehash(out/n)==h,'output integrity mismatch: '+n)
 return True

def evaluate_authorized(authorization,expected_subject,loader,output,*,attempts=1000,seed=42):
 """Shared production/synthetic path: loader is invoked only after exact approval."""
 approval=require_final_approval(authorization,expected_subject);started=time.perf_counter()
 payload=loader();ids=payload['ids'];y=payload['y'];validate_rows(ids,payload['frame_ids'],y)
 require(payload['feature_order']==payload['expected_feature_order'],'feature order mismatch')
 prob=payload['probabilities'];thresholds=payload['thresholds']
 now=datetime.datetime.now(datetime.timezone.utc).isoformat()
 meta={'schema':'A5_V4_FINAL_MANIFEST_1','created_at_utc':now,'scope':expected_subject['scope'],'authorization_sha256':filehash(authorization),'approval_reference':approval['reference'],'subject':expected_subject,'rows':len(ids),'aliases':{'A2':'A1','FINAL':'B3','REDUCED':'A3-10'},'primary_thresholds':thresholds,'evaluation_pre_export_seconds':time.perf_counter()-started}
 callback=None
 if 'xai_policy_sha256' in expected_subject:
  require('xai_callback' in payload,'XAI context missing')
  callback=payload['xai_callback']
 return export_evaluation(output,ids,y,prob,thresholds,payload['registry_reference'],meta,attempts=attempts,seed=seed,xai_callback=callback)

def predict_models(models,X,fit_classes):
 sys.path.insert(0,str(ROOT/'kaggle_registry_revised/src'))
 from registry_contract import ForbidFit
 prob={}
 with ForbidFit(fit_classes):
  for n in sorted(EXPECTED_MODELS-{'A2'}):
   require(np.array_equal(getattr(models[n],'classes_',None),[0,1]),'positive class order mismatch: '+n)
   prob[n]=models[n].predict_proba(X)[:,1]
 prob['A2']=prob['A1'];prob['FINAL']=prob['B3'];prob['REDUCED']=prob['A3-10']
 return prob

def real_loader(dev,source,data,split,*,dev_auth,evidence,team,authorization,release_subject=None):
 # Defense in depth: recompute the real subject and check approval even if called directly.
 current=subject(dev,dev_auth,source,data,split,evidence,team)
 if release_subject is None or release_subject.get('consumer_subject')!=current:raise PermissionError('validated release subject required')
 require_final_approval(authorization,release_subject)
 # Exact environment is checked before loading registry or test rows.
 sys.path.insert(0,str(pathlib.Path(source).resolve()/'src'))
 from diabetes_research.dev_v4 import environment
 environment()
 import pandas as pd,joblib
 sys.path.insert(0,str(ROOT/'kaggle_registry_revised/src'))
 from registry_contract import check_registry,ForbidFit
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel,model_configuration
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.pipeline import Pipeline
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 with zipfile.ZipFile(dev) as z:
  manifest=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'))
  registry=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));ts=check_registry(registry,features,selection,lock,manifest)
  models=registry['models'];config=model_configuration(models)
  for n in ('A1','B3'):config[n+'_native_xgboost']=models[n].named_steps['model'].core_.get_xgb_params()
  require(config==manifest['model_configurations'],'model settings mismatch')
  ids=np.load(split,allow_pickle=False)['test'];require(ids.ndim==1 and len(np.unique(ids))==len(ids),'invalid held-out identities')
  cols=features['B3'];wanted=set(map(int,ids));df=pd.read_csv(data,usecols=cols+['Diabetes_binary'],skiprows=lambda i:i>0 and i-1 not in wanted)
  df.index=np.sort(ids);df=df.loc[ids];X=df.loc[:,cols];y=df['Diabetes_binary'].to_numpy()
  validate_rows(ids,X.index.to_numpy(),y)
  require(list(X.columns)==cols,'feature order mismatch')
  prob=predict_models(models,X,(Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier))
  thresholds=ts['applied'];thresholds['FINAL']=thresholds['B3'];thresholds['REDUCED']=thresholds['A3-10']
  train_ids=np.load(split,allow_pickle=False)['train'];require(not np.intersect1d(train_ids,ids).size,'training/test overlap')
  train_set=set(map(int,train_ids));train=pd.read_csv(data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in train_set)
  train.index=np.sort(train_ids);train=train.loc[train_ids,cols]
  from explanation_runner import run_explanations
  context={'train':train,'held':X,'y':df['Diabetes_binary'],'probabilities':prob,'models':models,'features':features,'thresholds':thresholds}
  def xai_callback(output):
   # LIME fits its own reference scaler and Ridge surrogate; these are not predictive models.
   with ForbidFit((Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)):
    return run_explanations(context,output,acceptance(team),current['xai_policy_sha256'])
  return dict(ids=ids,frame_ids=X.index.to_numpy(),y=y,probabilities=prob,thresholds=thresholds,feature_order=list(X.columns),expected_feature_order=features['B3'],xai_callback=xai_callback,registry_reference={'archive_sha256':filehash(dev),'manifest_sha256':filehash_from_zip(z,'manifest.json'),'registry_sha256':manifest['artifact_sha256']['fitted_models.joblib'],'selection_lock_sha256':manifest['selection_lock_sha256'],'aliases':registry['aliases']})
def filehash_from_zip(z,name):return hashlib.sha256(z.read(name)).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['subject','run']);[p.add_argument('--'+x,required=True) for x in ('dev','dev-auth','source','data','split','evidence','team')];p.add_argument('--authorization');p.add_argument('--output');a=p.parse_args()
 s=subject(a.dev,a.dev_auth,a.source,a.data,a.split,a.evidence,a.team)
 if a.action=='subject':print(json.dumps(s,indent=2,sort_keys=True));return
 raise PermissionError('Run via release_runner.py with the full release evidence and exact human authorization')
if __name__=='__main__':main()
