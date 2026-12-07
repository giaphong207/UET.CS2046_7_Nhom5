"""Synthetic-only rehearsal. Never accepts external data, model, or subject input."""
import argparse,csv,hashlib,json,os,pathlib,resource,shutil,time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lime.lime_tabular import LimeTabularExplainer
from bootstrap_candidate import paired_bootstrap
from a5_core import metrics as classification_metrics
from case_selection import select_cases
from explanation_interfaces import PredictionAdapter
from explanation_candidate import shap_four,lime_cases
from scoped_fit_guard import ScopedFitGuard

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rehearsal(output):
 start=time.perf_counter();out=pathlib.Path(output);out.mkdir(parents=True,exist_ok=False)
 # This process cannot load external data or accept real models. Synthetic fitting is intentional.
 rng=np.random.default_rng(42);names=[f'f{i}' for i in range(21)];x=rng.normal(size=(650,21));y=(x[:,0]+x[:,1]-.3*x[:,2]+rng.normal(size=650)>.0).astype(int);df=pd.DataFrame(x,columns=names)
 train=df.iloc[:120];held=df.iloc[120:].copy();labels=y[120:];t=time.perf_counter()
 b3=LogisticRegression(max_iter=300).fit(train,y[:120]);a1=LogisticRegression(max_iter=300,class_weight='balanced').fit(train,y[:120]);selector=SelectFromModel(LogisticRegression(max_iter=300),threshold=-np.inf,max_features=10).fit(train,y[:120]);selected=list(np.asarray(names)[selector.get_support()]);reduced=LogisticRegression(max_iter=300).fit(train[selected],y[:120]);pipeline=Pipeline([('selection',selector),('model',reduced)])
 full=PredictionAdapter(b3,names,names,reduced=False);small=PredictionAdapter(pipeline,names,selected,reduced=True);classes=(Pipeline,LogisticRegression,SelectFromModel)
 # Guard all predictive fitting during inference and SHAP work.
 with ScopedFitGuard(classes,StandardScaler,LimeTabularExplainer,train.to_numpy()):
  pb=full.positive(held);pa=a1.predict_proba(held)[:,1];pr=small.positive(held[selected]);probs={'B1':pb,'B2':pb,'B3':pb,'FINAL':pb,'A1':pa,'A2':pa,'REDUCED':pr}
  metrics={'FINAL':classification_metrics(labels,pb,held.index.to_numpy(),.11393939393939392),'REDUCED':classification_metrics(labels,pr,held.index.to_numpy(),.4307070707070707)}
  thresholds={'A1':.5,'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'REDUCED':.4307070707070707}
  contrasts,draws,valid=paired_bootstrap(labels,probs,held.index.to_numpy(),thresholds)
  sampling_rng=np.random.default_rng(42);ids=np.sort(sampling_rng.choice(np.sort(held.index),500,replace=False));bgids=np.sort(sampling_rng.choice(np.sort(train.index),100,replace=False))
  results={};lime_input={}
  for alias,adapter in [('FINAL',full),('REDUCED',small)]:
   cases=select_cases(held.index.to_numpy(),labels,probs[alias],thresholds[alias]);local=sorted({v['row_id'] for cat in cases.values() for v in cat['cases']});ordered=list(ids)+[i for i in local if i not in set(ids)]
   sr=shap_four(adapter,train.loc[bgids,adapter.features].to_numpy(),held.loc[ordered,adapter.features].to_numpy());np.savez_compressed(out/(alias+'_shap.npz'),**{k:np.asarray(v) for k,v in sr.items()},row_ids=np.asarray(ordered),background_ids=bgids)
   results[alias]={'cases':cases,'shap_rows':len(ordered)};lime_input[alias]=(adapter,held.loc[local,adapter.features].to_numpy())
 # LIME uses its own independent guard per freshly constructed explainer.
 for alias,(adapter,rows) in lime_input.items():
  results[alias]['lime']=lime_cases(adapter,train.loc[:,adapter.features].to_numpy(),rows,categorical_indices=[],fit_classes=classes)
 import matplotlib
 matplotlib.use('Agg',force=True)
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots();ax.bar(['FINAL','REDUCED'],[metrics['FINAL']['average_precision'],metrics['REDUCED']['average_precision']]);ax.set_title('SYNTHETIC ONLY');fig.savefig(out/'synthetic_plot.png');plt.close(fig)
 with (out/'synthetic_contrasts.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
 np.savez_compressed(out/'synthetic_draws.npz',indices=draws,valid=valid)
 (out/'synthetic_results.json').write_text(json.dumps({'scope':'SYNTHETIC_ONLY','metrics':metrics,'results':results,'stage_after_setup_seconds':time.perf_counter()-t,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'wall_seconds':time.perf_counter()-start},indent=2,allow_nan=False)+'\n')
 def read_optional(path):
  try:return pathlib.Path(path).read_text().strip()
  except OSError:return None
 disk=shutil.disk_usage(out)
 resources={'scope':'SYNTHETIC_ONLY','elapsed_before_inventory_seconds':time.perf_counter()-start,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_memory_current':read_optional('/sys/fs/cgroup/memory.current'),'cgroup_memory_peak':read_optional('/sys/fs/cgroup/memory.peak'),'cgroup_memory_max':read_optional('/sys/fs/cgroup/memory.max'),'storage_free_bytes':disk.free,'output_bytes_before_resource_and_inventory':sum(p.stat().st_size for p in out.iterdir() if p.is_file()),'provider_limits':'UNKNOWN','setup_and_environment_replay':'see separate M5 command evidence'}
 (out/'synthetic_resources.json').write_text(json.dumps(resources,indent=2)+'\n')
 inv={p.name:sha(p) for p in out.iterdir() if p.is_file()};(out/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in sorted(inv.items())))
 print('SYNTHETIC_ONLY output:',out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);rehearsal(p.parse_args().output)
