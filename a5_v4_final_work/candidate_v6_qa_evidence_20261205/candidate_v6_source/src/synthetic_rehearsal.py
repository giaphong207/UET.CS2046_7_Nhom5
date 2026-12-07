"""Consolidated synthetic rehearsal using production writer and verifier.

No real inputs or models are accepted; synthetic fitting is intentional.
"""
import argparse,json,pathlib,resource,shutil,time
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from production_output import output
from verify_production import verify
from output_contract import write_json

def rehearsal(destination):
 start=time.perf_counter();root=pathlib.Path(destination);root.mkdir(parents=True,exist_ok=False)
 rng=np.random.default_rng(42);names=[f'f{i}' for i in range(21)];x=rng.normal(size=(650,21));y=(x[:,0]+x[:,1]-.3*x[:,2]+rng.normal(size=650)>0).astype(int);df=pd.DataFrame(x,columns=names);train=df.iloc[:120];held=df.iloc[120:];labels=y[120:]
 model=XGBClassifier(n_estimators=8,max_depth=2,n_jobs=1,random_state=42).fit(train,y[:120]);selector=SelectFromModel(LogisticRegression(max_iter=300),threshold=-np.inf,max_features=10).fit(train,y[:120]);selected=list(np.asarray(names)[selector.get_support()]);estimator=XGBClassifier(n_estimators=8,max_depth=2,n_jobs=1,random_state=42).fit(train[selected],y[:120]);pipeline=Pipeline([('selection',selector),('model',estimator)])
 inference_start=time.perf_counter();pb=model.predict_proba(held)[:,1];pr=estimator.predict_proba(held[selected])[:,1];probs={k:pb.copy() for k in ('B0','B1','B2','B3','A1','A2','A3-5','A3-15','A3-21','FINAL')};probs['A3-10']=pr.copy();probs['REDUCED']=pr.copy();inference_seconds=time.perf_counter()-inference_start
 thresholds={k:.5 for k in probs};thresholds.update({'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'A3-10':.4307070707070707,'REDUCED':.4307070707070707})
 subject={'schema':'SYNTHETIC_ONLY','scope':'SYNTHETIC_ONLY'};approval={'status':'SYNTHETIC_FIXTURE','subject':subject,'reference':'SYNTHETIC_ONLY'}
 payload={'ids':held.index.to_numpy(),'labels':labels,'probabilities':probs,'thresholds':thresholds,'features':{'B3':names,'A3-10':selected},'models':{'B3':model,'A3-10':pipeline},'held':held,'train':train,'fit_classes':(Pipeline,LogisticRegression,SelectFromModel,XGBClassifier)}
 out=output(payload,subject,approval,root/'output');result=verify(out,subject,approval,held.index.to_numpy(),train.index.to_numpy(),thresholds);write_json(root/'verification.json',result)
 def read(path):
  try:return pathlib.Path(path).read_text().strip()
  except OSError:return None
 disk=shutil.disk_usage(root);write_json(root/'resources.json',{'scope':'SYNTHETIC_ONLY','wall_seconds':time.perf_counter()-start,'synthetic_inference_seconds':inference_seconds,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_memory_current':read('/sys/fs/cgroup/memory.current'),'cgroup_memory_peak':read('/sys/fs/cgroup/memory.peak'),'cgroup_memory_max':read('/sys/fs/cgroup/memory.max'),'storage_free_bytes':disk.free,'output_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'provider_limits':'UNKNOWN','environment_setup':'M5 evidence separately'})
 print('SYNTHETIC_ONLY',json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();rehearsal(a.output)
