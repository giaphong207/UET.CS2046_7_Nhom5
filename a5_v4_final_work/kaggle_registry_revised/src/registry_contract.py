"""M0 validation contracts; helpers have no access to held-out data."""
import numpy as np
EXPECTED={'B0','B1','B2','B3','A1','A2','A3-5','A3-10','A3-15','A3-21'}
COUNTS={'B0':21,'B1':21,'B2':21,'B3':21,'A1':21,'A2':21,'A3-5':5,'A3-10':10,'A3-15':15,'A3-21':21}
def check_environment(python,actual,expected):
 if python!='3.13.18' or len(expected)!=48 or actual!=expected: raise ValueError('audited environment mismatch')
def check_registry(reg,features,selection,lock,manifest):
 models=reg['models']; aliases=reg['aliases']
 if set(models)!=EXPECTED or set(features)!=EXPECTED: raise ValueError('registry entries mismatch')
 if aliases!={'FINAL':'B3','REDUCED':'A3-10','A2':'A1'} or models['A1'] is not models['A2']: raise ValueError('alias mismatch')
 if selection!=lock['selection'] or selection!=reg['selection'] or reg['feature_sets']!=features: raise ValueError('selection binding mismatch')
 if selection['final_model']!='B3' or selection['reduced_model']!='A3-10' or selection['thresholds']!=manifest['thresholds'] or selection['final_threshold']!=selection['thresholds']['B3']: raise ValueError('threshold or selection mismatch')
 cols=features['B3']
 if len(cols)!=21 or len(set(cols))!=21: raise ValueError('invalid input features')
 for name in sorted(EXPECTED):
  names=features[name]
  if len(names)!=COUNTS[name] or len(set(names))!=len(names) or [c for c in cols if c in names]!=names: raise ValueError('feature order/count mismatch: '+name)
  model=models[name]
  if hasattr(model,'feature_names_in_') and list(model.feature_names_in_)!=cols: raise ValueError('pipeline feature order mismatch: '+name)
  if name.startswith('A3-'):
   support=np.asarray(model.named_steps['selection'].get_support(),dtype=bool)
   if support.shape!=(len(cols),) or list(np.asarray(cols)[support])!=names: raise ValueError('selection features mismatch: '+name)
 return {'searched':selection['thresholds'],'applied':{**selection['thresholds'],'A1':0.5},'reference':0.5}
def guard_validation(requested,allowed):
 a=np.asarray(requested); b=np.asarray(allowed)
 if a.ndim!=1 or b.ndim!=1 or len(a)!=len(b) or len(np.unique(a))!=len(a) or not np.array_equal(a,b): raise PermissionError('only canonical ordered validation rows allowed')
def compare(pred,saved):
 p=np.asarray(pred); q=np.asarray(saved)
 if p.ndim!=1 or q.ndim!=1 or p.shape!=q.shape or not np.isfinite(p).all() or not np.isfinite(q).all() or ((p<0)|(p>1)).any(): raise ValueError('invalid prediction vector')
 d=float(np.max(np.abs(p.astype(float)-q.astype(float))));result={'max_absolute_error':d,'exact_equal':bool(np.array_equal(p,q)),'within_tolerance':bool(np.allclose(p,q,rtol=0,atol=1e-7))}
 if not result['within_tolerance']: raise ValueError('validation probability mismatch: '+str(result))
 return result
class ForbidFit:
 def __init__(self,classes):self.classes=classes;self.old=[]
 def __enter__(self):
  def blocked(*a,**k): raise RuntimeError('fit forbidden during registry verification')
  for c in self.classes:self.old.append((c,c.fit));c.fit=blocked
 def __exit__(self,*a):
  for c,f in self.old:c.fit=f
