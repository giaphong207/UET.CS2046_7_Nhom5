"""In-memory candidate primitives; caller owns authorization and data boundaries.

No input loader, dataset reader, model deserializer, or official execution entrypoint.
"""
import time
import numpy as np
import pandas as pd
from a5_core import metrics
from bootstrap_candidate import paired_bootstrap
from case_selection import select_cases
from explanation_candidate import shap_four, lime_cases
from scoped_fit_guard import ScopedFitGuard

MODELS=('FINAL','REDUCED')
APPLIED={'A1':.5,'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'REDUCED':.4307070707070707}

def evaluate_candidate(ids,y,probabilities,thresholds):
 """Use one fixed draw matrix for all eight candidate contrasts."""
 for k,v in APPLIED.items():
  if k not in thresholds or float(thresholds[k])!=v:raise ValueError('frozen applied threshold mismatch: '+k)
 outputs={k:metrics(y,probabilities[k],ids,thresholds[k]) for k in MODELS}
 comparisons,draws,valid=paired_bootstrap(y,probabilities,ids,thresholds,attempts=1000,seed=42)
 return {'metrics':outputs,'comparisons':comparisons,'draws':draws,'valid':valid,'multiple_comparisons':'secondary F2 intervals are unadjusted'}

def explain_candidate(train,observation_features,y,probabilities,thresholds,adapters,fit_classes,categorical_indices):
 """Pure orchestration; requires separately authorized, already-selected data."""
 from lime.lime_tabular import LimeTabularExplainer
 from sklearn.preprocessing import StandardScaler
 if not isinstance(train,pd.DataFrame) or not isinstance(observation_features,pd.DataFrame):raise TypeError('frames required')
 if not train.index.is_unique or not observation_features.index.is_unique or len(np.intersect1d(train.index,observation_features.index)):raise ValueError('overlapping or duplicate identities')
 if len(train)<100 or len(observation_features)<500:raise ValueError('insufficient samples')
 labels=np.asarray(y)
 if labels.shape!=(len(observation_features),) or not np.isin(labels,[0,1]).all():raise ValueError('labels misaligned')
 for k,v in APPLIED.items():
  if k not in thresholds or float(thresholds[k])!=v:raise ValueError('frozen applied threshold mismatch: '+k)
 rng=np.random.default_rng(42);eval_ids=np.sort(rng.choice(np.sort(observation_features.index),500,replace=False));bg_ids=np.sort(rng.choice(np.sort(train.index),100,replace=False));result={}
 for model in MODELS:
  adapter=adapters[model];p=np.asarray(probabilities[model],dtype=float)
  if p.shape!=(len(observation_features),) or not np.isfinite(p).all():raise ValueError('invalid prediction alignment')
  cases=select_cases(observation_features.index.to_numpy(),labels,p,thresholds[model]);local=sorted({v['row_id'] for cat in cases.values() for v in cat['cases']});seen=set(eval_ids.tolist());ids=eval_ids.tolist()+[v for v in local if v not in seen]
  full_frame=observation_features.loc[ids,adapter.full];expected=pd.Series(p,index=observation_features.index).loc[ids].to_numpy()
  with ScopedFitGuard(fit_classes,StandardScaler,LimeTabularExplainer,train.loc[:,adapter.features].to_numpy(dtype=float)):
   actual=adapter.positive(full_frame.loc[:,adapter.features]);pipeline=np.asarray(adapter.pipeline.predict_proba(full_frame))[:,1]
   if not np.allclose(actual,expected,rtol=0,atol=1e-7) or not np.allclose(pipeline,expected,rtol=0,atol=1e-7):raise ValueError('adapter or pipeline mismatch')
   started=time.perf_counter();shap=shap_four(adapter,train.loc[bg_ids,adapter.features].to_numpy(dtype=float),full_frame.loc[:,adapter.features].to_numpy(dtype=float))
  shap_seconds=time.perf_counter()-started;started=time.perf_counter();lime=lime_cases(adapter,train.loc[:,adapter.features].to_numpy(dtype=float),observation_features.loc[local,adapter.features].to_numpy(dtype=float),categorical_indices=categorical_indices[model],fit_classes=fit_classes)
  result[model]={'cases':cases,'shap':shap,'shap_row_ids':ids,'lime':lime,'lime_row_ids':local,'shap_seconds':shap_seconds,'lime_seconds':time.perf_counter()-started}
 return {'global_row_ids':eval_ids,'background_row_ids':bg_ids,'models':result}
