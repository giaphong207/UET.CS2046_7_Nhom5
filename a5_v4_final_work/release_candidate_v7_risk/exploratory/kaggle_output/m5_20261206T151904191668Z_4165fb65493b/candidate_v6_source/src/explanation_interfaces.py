"""Versioned XAI candidate; no data access or execution occurs on import."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

POLICY_PATH=Path(__file__).resolve().parent/'A5_V4_XAI_POLICY_PROPOSAL.json'
IMPLEMENTED_POLICY_SHA256='338d0bc400e3df477a85e3101eeaedf465f91b5cc79351e02bb96564b16b7886'
def policy_digest():return hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()
def require_explanation_policy(approval,expected_digest):
 if not isinstance(approval,dict) or approval.get('xai_policy') is not True or approval.get('xai_policy_sha256')!=expected_digest or expected_digest!=policy_digest() or expected_digest!=IMPLEMENTED_POLICY_SHA256:raise PermissionError('Exact XAI policy acceptance required')
 return json.loads(POLICY_PATH.read_text())
def _ordered_ids(ids):
 a=np.asarray(ids)
 if a.ndim!=1 or not len(a) or a.dtype.kind not in 'iu' or len(np.unique(a))!=len(a):raise ValueError('invalid canonical row IDs')
 return a

def choose_samples(train_ids,test_ids,*,n_eval=500,n_background=100,seed=42):
 train=_ordered_ids(train_ids);test=_ordered_ids(test_ids)
 if np.intersect1d(train,test).size:raise ValueError('background must be training-only')
 if n_eval>len(test) or n_background>len(train) or min(n_eval,n_background)<1:raise ValueError('insufficient sample size')
 rng=np.random.default_rng(seed);return np.sort(rng.choice(np.sort(test),n_eval,replace=False)),np.sort(rng.choice(np.sort(train),n_background,replace=False))

def choose_cases(ids,y,prob,threshold,seed=42):
 ids=_ordered_ids(ids);y=np.asarray(y);prob=np.asarray(prob,dtype=float)
 if y.ndim!=1 or prob.ndim!=1 or len(y)!=len(ids) or len(prob)!=len(ids) or not np.isin(y,[0,1]).all() or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any() or not 0<=threshold<=1:raise ValueError('invalid aligned cases')
 pred=prob>=threshold;rng=np.random.default_rng(seed);out={}
 for cat,truth,prediction in [('TP',1,True),('TN',0,False),('FP',0,True),('FN',1,False)]:
  candidates=np.sort(ids[(y==truth)&(pred==prediction)])
  out[cat]={'candidate_count':len(candidates),'row_id':int(rng.choice(candidates)) if len(candidates) else None,'status':'SELECTED' if len(candidates) else 'NOT_AVAILABLE'}
 return out

class PredictionAdapter:
 def __init__(self,model,full_features,selected_features,*,reduced):
  self.full=list(full_features);self.features=list(selected_features);self.pipeline=model;self.reduced=reduced
  if len(set(self.full))!=len(self.full) or len(set(self.features))!=len(self.features) or [x for x in self.full if x in self.features]!=self.features:raise ValueError('invalid feature subset/order')
  if reduced:
   if set(model.named_steps)!={'selection','model'}:raise ValueError('unexpected reduced pipeline')
   selector=model.named_steps['selection'];support=np.asarray(selector.get_support(),dtype=bool)
   if support.shape!=(len(self.full),) or list(np.asarray(self.full)[support])!=self.features:raise ValueError('selector differs from locked features')
   self.estimator=model.named_steps['model']
  else:
   if self.features!=self.full:raise ValueError('FINAL requires full ordered features')
   self.estimator=model
  classes=getattr(self.estimator,'classes_',None)
  if not np.array_equal(classes,[0,1]):raise ValueError('positive-class identity mismatch')
  names=getattr(self.estimator,'feature_names_in_',None)
  if names is not None and list(names)!=self.features:raise ValueError('fitted estimator feature order mismatch')
 def positive(self,values):
  if isinstance(values,pd.DataFrame):
   if list(values.columns)!=self.features:raise ValueError('explanation feature order mismatch')
   frame=values
  else:
   a=np.asarray(values)
   if a.ndim!=2 or a.shape[1]!=len(self.features):raise ValueError('explanation input shape')
   frame=pd.DataFrame(a,columns=self.features)
  p=np.asarray(self.estimator.predict_proba(frame))
  if p.shape!=(len(frame),2) or not np.isfinite(p).all() or ((p<0)|(p>1)).any() or not np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-6):raise ValueError('invalid class probabilities')
  return p[:,1]
 def lime(self,values):
  p=self.positive(values);return np.column_stack((1-p,p))
 def verify_pipeline(self,full_frame,reference):
  if list(full_frame.columns)!=self.full:raise ValueError('pipeline input feature order mismatch')
  p=self.positive(full_frame.loc[:,self.features]);reference=np.asarray(reference)
  if p.shape!=reference.shape or not np.allclose(p,reference,rtol=0,atol=1e-7):raise ValueError('adapter/pipeline probability mismatch')
  return float(np.max(np.abs(p-reference)))
