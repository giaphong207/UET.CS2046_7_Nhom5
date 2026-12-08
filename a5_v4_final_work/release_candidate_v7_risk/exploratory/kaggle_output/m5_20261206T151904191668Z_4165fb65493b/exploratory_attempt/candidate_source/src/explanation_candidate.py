"""In-memory candidate XAI operations. No input loading or official execution entrypoint."""
import hashlib, math
import numpy as np
from scoped_fit_guard import ScopedFitGuard
from case_selection import lime_fidelity_warning

SHAP_PERMUTATIONS=4
LIME_SAMPLES=5000
SHAP_VERSION='0.54.1'

def shap_four(adapter, reference, rows, *, seed=42):
 """Four complete permutation cycles per row, pinned implementation, additivity checked."""
 import shap
 from shap.explainers import _permutation
 from shap.utils import _masked_model
 from shap.utils._masked_model import MaskedModel
 digest=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest()
 if (shap.__version__!=SHAP_VERSION or digest(_permutation.__file__)!='0335c1878dead19e07c3c7de87a7feb0deedf618696a29437d7a69db87e34f8f' or digest(_masked_model.__file__)!='f0d5fd1bdb771bf73614ae96c4910272ca457875a0dfa0274973ddfcfcf62713'):raise RuntimeError('SHAP implementation mismatch')
 ref=np.asarray(reference,dtype=float);xs=np.asarray(rows,dtype=float)
 if ref.ndim!=2 or xs.ndim!=2 or ref.shape[1]!=xs.shape[1] or len(ref)!=100 or not 1<=len(xs)<=508 or not np.isfinite(ref).all() or not np.isfinite(xs).all():raise ValueError('invalid features')
 masker=shap.maskers.Independent(ref,max_samples=len(ref));e=shap.PermutationExplainer(adapter.positive,masker,seed=seed)
 values=[];bases=[];vary=[];budgets=[]
 for x in xs:
  n=int(len(MaskedModel(e.model,masker,e.link,e.linearize_link,x).varying_inputs()))
  if n==0:raise ValueError('zero varying features')
  budget=SHAP_PERMUTATIONS*(2*n+1); result=e(x[None,:],max_evals=budget,batch_size=20,silent=True)
  values.append(np.asarray(result.values)[0]);bases.append(float(np.asarray(result.base_values).reshape(-1)[0]));vary.append(n);budgets.append(budget)
 values=np.asarray(values);bases=np.asarray(bases);pred=np.asarray(adapter.positive(xs));residual=bases+values.sum(axis=1)-pred
 if not np.isfinite(values).all() or not np.isfinite(bases).all() or not np.isfinite(pred).all() or not np.allclose(residual,0,rtol=0,atol=1e-5):raise ValueError('SHAP additivity failed')
 return {'values':values,'base_values':bases,'predictions':pred,'residuals':residual,'varying_features':vary,'max_evals':budgets,'effective_permutations':[SHAP_PERMUTATIONS]*len(xs)}

def lime_cases(adapter, reference, rows, *, categorical_indices, fit_classes, seed=42):
 """Fresh explainers, one guarded reference fit per case; return every explanation."""
 from lime.lime_tabular import LimeTabularExplainer
 from sklearn.preprocessing import StandardScaler
 ref=np.asarray(reference,dtype=float);xs=np.asarray(rows,dtype=float)
 if ref.ndim!=2 or xs.ndim!=2 or ref.shape[1]!=len(adapter.features) or xs.shape[1]!=ref.shape[1] or not np.isfinite(ref).all() or not np.isfinite(xs).all():raise ValueError('invalid features')
 out=[]
 for x in xs:
  calls={'rows':0,'calls':0}
  def predict(x):
   calls['rows']+=len(x);calls['calls']+=1;return adapter.lime(x)
  with ScopedFitGuard(fit_classes,StandardScaler,LimeTabularExplainer,ref):
   e=LimeTabularExplainer(ref,feature_names=adapter.features,categorical_features=categorical_indices,mode='classification',class_names=['0','1'],discretize_continuous=True,discretizer='quartile',feature_selection='auto',random_state=seed)
   ex=e.explain_instance(x,predict,labels=(1,),num_features=min(10,len(adapter.features)),num_samples=LIME_SAMPLES,distance_metric='euclidean')
  if calls['rows']!=LIME_SAMPLES:raise ValueError('wrong perturbation count')
  original=float(np.asarray(ex.predict_proba)[1]);expected=float(np.asarray(adapter.lime(x[None,:]))[0,1])
  if not np.isclose(original,expected,rtol=0,atol=1e-7):raise ValueError('LIME original probability mismatch')
  score=float(ex.score);out.append({'weighted_r2':score if math.isfinite(score) else None,'fidelity_warning':lime_fidelity_warning(score),'original_probability':original,'contributions':[(int(i),float(v)) for i,v in ex.as_map()[1]],'prediction_calls':calls['calls'],'prediction_rows':calls['rows']})
 return out
