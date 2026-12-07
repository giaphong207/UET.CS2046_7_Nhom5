"""Deterministic shared case IDs for SHAP and LIME; no explanation-dependent selection."""
import numpy as np

def select_cases(ids,y,probabilities,threshold):
 ids=np.asarray(ids);y=np.asarray(y);p=np.asarray(probabilities,dtype=float)
 if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(np.unique(ids))!=len(ids) or y.shape!=ids.shape or p.shape!=ids.shape or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('invalid aligned inputs')
 out={};pred=p>=threshold
 for name,t,c in [('TP',1,True),('TN',0,False),('FP',0,True),('FN',1,False)]:
  ix=np.flatnonzero((y==t)&(pred==c));chosen=[]
  if len(ix):
   median=float(np.median(p[ix]));mid=min(ix,key=lambda i:(abs(float(p[i])-median),int(ids[i])))
   extreme=(max if name in ('TP','FP') else min)(p[ix]);ext=min((i for i in ix if p[i]==extreme),key=lambda i:int(ids[i]))
   chosen.append({'row_id':int(ids[mid]),'probability':float(p[mid]),'roles':['median']})
   role='highest' if name in ('TP','FP') else 'lowest'
   if mid==ext:chosen[0]['roles'].append(role)
   else:chosen.append({'row_id':int(ids[ext]),'probability':float(p[ext]),'roles':[role]})
  out[name]={'candidate_count':len(ix),'status':'SELECTED' if len(ix) else 'NOT_AVAILABLE','cases':chosen}
 return out

def lime_fidelity_warning(value):
 value=float(value)
 if not np.isfinite(value):return 'NONFINITE_FIDELITY'
 if value<0:return 'SEVERE_LOCAL_FIDELITY_WARNING'
 if value<.5:return 'LOW_LOCAL_FIDELITY_WARNING'
 return 'NO_WARNING_UNDER_INTERNAL_CRITERION'
