"""Candidate SHAP/LIME implementation; caller must enforce authorization first."""
import csv,hashlib,json,resource,time
from pathlib import Path
import numpy as np
from explanation_interfaces import PredictionAdapter,choose_samples,choose_cases,require_explanation_policy,policy_digest

def _json(path,data):
 with Path(path).open('x') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def _csv(path,rows):
 with Path(path).open('x',newline='') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def _sample_hash(a):return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def _plots_setup():
 import matplotlib
 matplotlib.use('Agg',force=True)
 import matplotlib.pyplot as plt
 return plt
def _save_fig(plt,path):
 plt.tight_layout();plt.savefig(str(path)+'.png',dpi=300,bbox_inches='tight');plt.savefig(str(path)+'.pdf',bbox_inches='tight');plt.close('all')
def validate_shap(values,base,pred,n,features,atol=1e-5):
 values=np.asarray(values,dtype=float);base=np.asarray(base,dtype=float);pred=np.asarray(pred,dtype=float)
 if values.shape!=(n,features) or base.shape!=(n,) or pred.shape!=(n,) or not all(np.isfinite(x).all() for x in (values,base,pred)):raise ValueError('invalid SHAP values/base shapes')
 residual=base+values.sum(axis=1)-pred
 if np.max(np.abs(residual),initial=0)>atol:raise ValueError('SHAP additivity mismatch')
 return residual

def run_shap(adapter,train,held,eval_ids,bg_ids,cases,out,*,n_evals=None,chunk_size=25,batch_size=20,seed=42):
 import shap
 plt=_plots_setup();start=time.perf_counter();out=Path(out);out.mkdir(parents=True,exist_ok=False)
 case_ids=[v['row_id'] for v in cases.values() if v['row_id'] is not None]
 extra=[i for i in case_ids if i not in set(map(int,eval_ids))];all_ids=np.asarray(list(map(int,eval_ids))+extra,dtype=np.int64)
 sample=held.loc[all_ids,adapter.features];background=train.loc[bg_ids,adapter.features]
 max_evals=n_evals or 2*len(adapter.features)+1
 if max_evals<2*len(adapter.features)+1:raise ValueError('insufficient SHAP evaluations')
 np.random.seed(seed)
 masker=shap.maskers.Independent(background,max_samples=len(background));explainer=shap.Explainer(adapter.positive,masker,algorithm='permutation',seed=seed)
 parts=[explainer(sample.iloc[i:i+chunk_size],max_evals=max_evals,batch_size=batch_size) for i in range(0,len(sample),chunk_size)]
 values=np.concatenate([np.asarray(x.values) for x in parts]);base=np.concatenate([np.atleast_1d(x.base_values) for x in parts]);pred=adapter.positive(sample)
 residual=validate_shap(values,base,pred,len(sample),len(adapter.features));n=len(eval_ids)
 exp=shap.Explanation(values=values[:n],base_values=base[:n],data=sample.iloc[:n].to_numpy(),feature_names=adapter.features)
 np.savez_compressed(out/'shap_values.npz',values=values,base_values=base,data=sample.to_numpy(),row_ids=all_ids,global_row_ids=eval_ids,background_row_ids=bg_ids,additivity_residuals=residual,feature_names=np.asarray(adapter.features,dtype='U'))
 _csv(out/'shap_global_importance.csv',[{'feature':feature,'mean_absolute_shap':float(np.abs(values[:n,i]).mean()),'mean_signed_shap':float(values[:n,i].mean())} for i,feature in enumerate(adapter.features)])
 shap.plots.beeswarm(exp,max_display=len(adapter.features),show=False);plt.title('SHAP | '+out.parent.name+' | '+str(len(adapter.features))+' features | P(class 1)');_save_fig(plt,out/'shap_beeswarm')
 shap.plots.bar(exp,max_display=len(adapter.features),show=False);plt.title('Mean |SHAP| | '+out.parent.name+' | '+str(len(adapter.features))+' features | P(class 1)');_save_fig(plt,out/'shap_bar')
 for category,info in cases.items():
  if info['row_id'] is None:continue
  ix=int(np.flatnonzero(all_ids==info['row_id'])[0]);local=shap.Explanation(values=values[ix],base_values=base[ix],data=sample.iloc[ix].to_numpy(),feature_names=adapter.features)
  shap.plots.waterfall(local,max_display=len(adapter.features),show=False);plt.title('SHAP '+out.parent.name+' '+category+' | '+str(len(adapter.features))+' features | P(class 1)');_save_fig(plt,out/('shap_waterfall_'+category))
 meta={'model':out.parent.name,'output':'positive-class probability','feature_names':adapter.features,'global_count':n,'background_count':len(bg_ids),'max_evals':max_evals,'chunk_size':chunk_size,'batch_size':batch_size,'seed':seed,'max_abs_additivity_residual':float(np.max(np.abs(residual),initial=0)),'additivity_atol':1e-5,'elapsed_seconds':time.perf_counter()-start,'max_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 _json(out/'shap_metadata.json',meta);return meta

def feature_metadata(features,policy):
 types=policy['feature_types'];binary=types['binary'];ordinal=types['ordinal_as_categorical'];continuous=types['continuous_or_day_counts_discretized']
 if len(set(binary+ordinal+continuous))!=len(binary+ordinal+continuous) or any(x not in binary+ordinal+continuous for x in features):raise ValueError('unknown or duplicate feature semantics')
 return {'binary':[x for x in features if x in binary],'ordinal_as_categorical':[x for x in features if x in ordinal],'continuous_or_day_counts_discretized':[x for x in features if x in continuous],'categorical_indices':[i for i,x in enumerate(features) if x in binary+ordinal]}

def run_lime(adapter,train,held,y,prob,threshold,cases,out,policy,*,seed=42,num_samples=5000):
 from lime.lime_tabular import LimeTabularExplainer
 plt=_plots_setup();out=Path(out);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();feature_types=feature_metadata(adapter.features,policy);reference=train.loc[:,adapter.features];rows=[];details={}
 for category,info in cases.items():
  row_id=info['row_id']
  if row_id is None:details[category]=info;continue
  explainer=LimeTabularExplainer(reference.to_numpy(dtype=float),feature_names=adapter.features,categorical_features=feature_types['categorical_indices'],mode='classification',class_names=['0','1'],discretize_continuous=True,discretizer='quartile',feature_selection='auto',random_state=seed)
  x=held.loc[row_id,adapter.features].to_numpy(dtype=float)
  ex=explainer.explain_instance(x,adapter.lime,labels=(1,),num_features=min(10,len(adapter.features)),num_samples=num_samples,distance_metric='euclidean')
  weights=ex.as_list(label=1); mapping=ex.as_map()[1]
  if len(weights)!=len(mapping):raise ValueError('LIME feature mapping mismatch')
  prediction=float(prob.loc[row_id]);model_prediction=float(np.asarray(ex.predict_proba)[1]);fidelity=float(ex.score)
  details[category]={'row_id':int(row_id),'candidate_count':info['candidate_count'],'truth':int(y.loc[row_id]),'predicted_class':int(prediction>=threshold),'model_probability':prediction,'lime_model_probability':model_prediction,'applied_threshold':float(threshold),'category':category,'intercept':float(ex.intercept[1]),'local_surrogate_prediction':float(np.ravel(ex.local_pred)[0]),'weighted_r2':fidelity,'seed':seed,'num_samples':num_samples}
  if not np.isclose(prediction,model_prediction,rtol=0,atol=1e-7):raise ValueError('LIME original prediction differs')
  for (condition,weight),(ix,mapped_weight) in zip(weights,mapping):
   if not np.isclose(weight,mapped_weight):raise ValueError('LIME weight mapping mismatch')
   rows.append({'category':category,'row_id':int(row_id),'feature':adapter.features[ix],'condition':condition,'weight':float(weight)})
  fig=ex.as_pyplot_figure(label=1);fig.suptitle('LIME '+out.parent.name+' '+category+' | '+str(len(adapter.features))+' features | P(class 1); weighted R²='+format(fidelity,'.3f'));_save_fig(plt,out/('lime_'+category))
 _csv(out/'lime_contributions.csv',rows)
 _json(out/'lime_metadata.json',{'model':out.parent.name,'feature_names':adapter.features,'feature_types':feature_types,'cases':details,'background_scope':'training rows only','background_rows':len(reference),'training_row_ids_sha256':_sample_hash(reference.index),'seed':seed,'num_samples':num_samples,'surrogate':'LIME default Ridge(alpha=1, fit_intercept=True), kernel weighted','feature_selection':'auto','discretizer':'quartile','elapsed_seconds':time.perf_counter()-start,'max_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 return details

def run_explanations(context,out,team,expected_policy_digest,*,n_eval=500,n_background=100,lime_samples=5000):
 policy=require_explanation_policy(team,expected_policy_digest)
 train=context['train'];held=context['held'];y=context['y'];probs=context['probabilities'];models=context['models'];features=context['features'];thresholds=context['thresholds']
 if list(train.columns)!=features['B3'] or list(held.columns)!=features['B3'] or not train.index.is_unique or not held.index.is_unique or not y.index.equals(held.index):raise ValueError('XAI row or feature alignment mismatch')
 eval_ids,bg_ids=choose_samples(train.index,held.index,n_eval=n_eval,n_background=n_background,seed=42)
 out=Path(out);out.mkdir(parents=True,exist_ok=False);_json(out/'sampling.json',{'eval_ids':eval_ids.tolist(),'background_ids':bg_ids.tolist(),'seed':42,'policy_sha256':expected_policy_digest})
 for alias,model_id in [('FINAL','B3'),('REDUCED','A3-10')]:
  adapter=PredictionAdapter(models[model_id],features['B3'],features[model_id],reduced=alias=='REDUCED')
  probability=np.asarray(probs[alias]);
  if probability.shape!=(len(held),):raise ValueError('XAI prediction row mismatch')
  import pandas as pd
  p=pd.Series(probability,index=held.index);cases=choose_cases(held.index,y.to_numpy(),probability,thresholds[alias]);ids=sorted(set(eval_ids.tolist()+[c['row_id'] for c in cases.values() if c['row_id'] is not None]))
  delta=adapter.verify_pipeline(held.loc[ids],p.loc[ids].to_numpy())
  model_out=out/alias;model_out.mkdir();_json(model_out/'cases.json',cases)
  run_shap(adapter,train,held,eval_ids,bg_ids,cases,model_out/'shap')
  run_lime(adapter,train,held,y,p,thresholds[alias],cases,model_out/'lime',policy,num_samples=lime_samples)
  _json(model_out/'adapter_verification.json',{'model':model_id,'max_absolute_difference':delta,'tested_row_ids':ids,'feature_names':adapter.features})
 return {'status':'COMPLETED','policy_sha256':expected_policy_digest,'targets':['FINAL','REDUCED']}
