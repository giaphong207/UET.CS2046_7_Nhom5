"""Validation-feature capacity observation; synthetic labels, no fit and no held-out rows."""
import argparse, hashlib, io, json, os, pathlib, resource, shutil, sys, time, zipfile
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--m0',required=True);p.add_argument('--data',required=True);p.add_argument('--work',required=True);args=p.parse_args()
root=pathlib.Path(args.work);root.mkdir(parents=True,exist_ok=False);source=pathlib.Path(args.source);sys.path.insert(0,str(source/'src'))
import numpy as np, pandas as pd, joblib
from m0_transport import recover_m0
from verify_inputs import verify
from registry_contract import check_registry
from scoped_fit_guard import ScopedFitGuard
from a5_core import metrics
from verify_production import independent_metrics
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lime.lime_tabular import LimeTabularExplainer

def mem():
 def get(p):
  try:return pathlib.Path(p).read_text().strip()
  except OSError:return None
 d=shutil.disk_usage(root);return {'ru_maxrss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_current':get('/sys/fs/cgroup/memory.current'),'cgroup_peak':get('/sys/fs/cgroup/memory.peak'),'cgroup_max':get('/sys/fs/cgroup/memory.max'),'disk_free':d.free,'disk_total':d.total}
def measure(name,fn):
 t=time.perf_counter();value=fn();stages[name]={'seconds':time.perf_counter()-t,'resources':mem()};return value
start=time.perf_counter();stages={};(root/'SCOPE.txt').write_text('VALIDATION_FEATURES_ONLY; SYNTHETIC_LABELS; NO_FIT; NO_HELD_OUT_OBSERVATIONS\n')
def init():
 recovered=recover_m0(args.m0,root/'m0_recovered');a4=recovered/'a4';dev=recovered/'original_dev.zip';auth=recovered/'A4_DEV_AUTHORIZATION.json';split=a4/'shared_splits/shared_split_indices.npz';ident=verify(dev,auth,a4,args.data,split)
 sys.path.insert(0,str(a4/'src'))
 from diabetes_research.modeling import FoldAwareXGB,ExactTopKSelectFromModel
 with np.load(split,allow_pickle=False) as s:
  val=s['validation'].copy();train=s['train'].copy();test=s['test'].copy()
 if len(val)!=38052 or len(np.unique(val))!=len(val) or np.intersect1d(val,test).size or np.intersect1d(val,train).size:raise ValueError('split invalid')
 with zipfile.ZipFile(dev) as z:
  features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'));manifest=json.loads(z.read('manifest.json'))
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));thresholds=check_registry(reg,features,selection,lock,manifest)['applied']
  saved=np.load(io.BytesIO(z.read('validation_predictions.npz')),allow_pickle=False)
  if not np.array_equal(saved['row_index'],val):raise ValueError('saved validation ordering mismatch')
  expected={k:saved[k].copy() for k in ('B3','A3-10')}
 return ident,val,features,thresholds,reg,expected,(Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)
identity,ids,features,thresholds,registry,expected,classes=measure('identity_model_load',init)
def read_validation():
 wanted=set(map(int,ids));cols=features['B3']
 # Target column excluded. skiprows selects validation positions only; hashing above reads full file bytes.
 frame=pd.read_csv(args.data,usecols=cols,skiprows=lambda i:i>0 and i-1 not in wanted)
 if len(frame)!=len(ids):raise ValueError('row count mismatch')
 frame.index=np.sort(ids);return frame.loc[ids,cols]
X=measure('validation_feature_read',read_validation)
def inference():
 out={}
 with ScopedFitGuard(classes,StandardScaler,LimeTabularExplainer,None):
  for k in sorted(set(registry['models'])-{'A2'}):
   model=registry['models'][k]
   if not np.array_equal(model.classes_,[0,1]):raise ValueError('class order')
   out[k]=model.predict_proba(X)[:,1]
 for k in expected:
  if not np.allclose(out[k],expected[k],rtol=0,atol=1e-7):raise ValueError('validation model mismatch '+k)
 out['A2']=out['A1'];out['FINAL']=out['B3'];out['REDUCED']=out['A3-10'];return out
probs=measure('all_model_inference',inference);thresholds.update({'FINAL':thresholds['B3'],'REDUCED':thresholds['A3-10']})
y=(np.random.default_rng(2031).random(len(ids))<.14).astype(int)
if len(np.unique(y))!=2:raise ValueError('synthetic labels single class')
def eval_metrics():
 return [(k,t,metrics(y,v,ids,t)) for k,v in probs.items() for t in (thresholds[k],.5)]
measurements=measure('synthetic_label_metrics',eval_metrics)
tmp=root/'private_temp';tmp.mkdir()
def outputs():
 np.savez_compressed(tmp/'predictions.npz',row_index=ids,y_true=y,**probs)
 # Worst-case uncompressed draw payload, no bootstrap operation repeated; random bytes resist compression.
 with (tmp/'bootstrap_payload.bin').open('wb') as f:
  remaining=304416000
  while remaining:
   n=min(1048576,remaining);f.write(os.urandom(n));remaining-=n
 return sum(f.stat().st_size for f in tmp.iterdir())
written=measure('serialization_and_synthetic_payload',outputs)
def plots():
 import matplotlib;matplotlib.use('Agg',force=True)
 import matplotlib.pyplot as plt
 rng=np.random.default_rng(42)
 for model,nfeatures in [('FINAL',21),('REDUCED',10)]:
  for i in range(17):
   fig,ax=plt.subplots();ax.barh([f'f{j}' for j in range(nfeatures)],rng.normal(size=nfeatures));fig.tight_layout();fig.savefig(tmp/f'{model}_{i}.png');plt.close(fig)
measure('synthetic_plot_generation',plots)
def verification():
 for k,t,result in measurements:
  check=independent_metrics(y,probs[k],t)
  for n,v in result.items():
   if not np.isclose(v,check[n],atol=1e-12,rtol=0,equal_nan=True):raise ValueError('independent metric mismatch '+n)
 with np.load(tmp/'predictions.npz',allow_pickle=False) as z:
  for k in probs:
   if not np.array_equal(z[k],probs[k]):raise ValueError('serialization mismatch')
 inventory={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(tmp.iterdir()) if f.is_file()}
 return inventory
inventory=measure('independent_nonbootstrap_checks',verification)
def archive():
 dest=root/'private_custody_simulation.zip'
 with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(tmp.iterdir()):z.write(f,f.name)
 with zipfile.ZipFile(dest) as z:
  if z.testzip() is not None or len(z.namelist())!=len(set(z.namelist())):raise ValueError('archive corrupt')
  for name,h in inventory.items():
   with z.open(name) as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=h:raise ValueError('archive mismatch')
 return dest.stat().st_size
archive_bytes=measure('archive_export_and_crc_inventory_check',archive)
summary={'scope':'VALIDATION_FEATURES_ONLY_SYNTHETIC_LABELS_NO_FIT','validation_count':len(ids),'model_count':len(set(registry['models'])-{'A2'}),'input_identity':identity,'stages':stages,'temporary_output_bytes_before_plots':written,'temporary_output_bytes_total':sum(f.stat().st_size for f in tmp.iterdir()),'archive_bytes':archive_bytes,'end_to_end_seconds':time.perf_counter()-start,'resources':mem(),'limitations':'Validation observations; bootstrap and XAI not repeated. 304416000 random bytes substitute worst-case raw draw payload; synthetic plots and labels. Remaining verification covers metrics/prediction roundtrip/inventory, not full production verifier. No capacity upper bound.'}
# Remove validation predictions, synthetic metrics and custody simulation; preserve resource-only report.
shutil.rmtree(tmp);(root/'private_custody_simulation.zip').unlink();shutil.rmtree(root/'m0_recovered');(root/'capacity_report.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
