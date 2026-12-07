"""Serialize already-authorized candidate outputs; keeps incomplete directories on failure."""
import csv,hashlib,json,pathlib,time
import numpy as np
from a5_core import metrics
from integrated_candidate import evaluate_candidate,explain_candidate
from explanation_interfaces import PredictionAdapter
from output_contract import inventory,write_json,sha
import resource

CATEGORICAL={'HighBP','HighChol','CholCheck','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity','Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','DiffWalk','Sex','GenHlth','Age','Education','Income'}

def output(payload,subject,authorization,out):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();ids=payload['ids'];y=payload['labels'];prob=payload['probabilities'];thresholds=payload['thresholds'];features=payload['features'];models=payload['models'];held=payload['held'];train=payload['train'];fit=payload['fit_classes']
 timings={};stage=time.perf_counter()
 if not np.array_equal(prob['A1'],prob['A2']) or not np.array_equal(prob['FINAL'],prob['B3']) or not np.array_equal(prob['REDUCED'],prob['A3-10']):raise ValueError('alias mismatch')
 np.savez_compressed(out/'predictions.npz',row_index=ids,y_true=y,**prob)
 rows=[{'model':k,**metrics(y,prob[k],ids,thresholds[k])} for k in sorted(prob)]
 with (out/'metrics.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (out/'reference_metrics.csv').open('x',newline='') as f:
  reference=[{'model':k,**metrics(y,prob[k],ids,.5)} for k in sorted(prob)]
  w=csv.DictWriter(f,fieldnames=list(reference[0]));w.writeheader();w.writerows(reference)
 timings['metrics_serialization_seconds']=time.perf_counter()-stage;stage=time.perf_counter()
 evaluation=evaluate_candidate(ids,y,prob,thresholds)
 timings['bootstrap_and_two_metrics_seconds']=time.perf_counter()-stage;stage=time.perf_counter()
 with (out/'bootstrap.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(evaluation['comparisons'][0]));w.writeheader();w.writerows(evaluation['comparisons'])
 np.savez_compressed(out/'bootstrap_draws.npz',row_index=ids,indices=evaluation['draws'],valid=evaluation['valid'])
 adapters={'FINAL':PredictionAdapter(models['B3'],features['B3'],features['B3'],reduced=False),'REDUCED':PredictionAdapter(models['A3-10'],features['B3'],features['A3-10'],reduced=True)}
 cat={key:[i for i,x in enumerate(a.features) if x in CATEGORICAL] for key,a in adapters.items()}
 result=explain_candidate(train,held,y,prob,thresholds,adapters,fit,cat)
 timings['shap_and_lime_combined_seconds']=time.perf_counter()-stage;timings['per_model']={k:{'shap_seconds':v['shap_seconds'],'lime_seconds':v['lime_seconds']} for k,v in result['models'].items()};stage=time.perf_counter()
 write_json(out/'sampling.json',{'global_row_ids':result['global_row_ids'].tolist(),'background_row_ids':result['background_row_ids'].tolist()})
 for name,item in result['models'].items():
  d=out/name;d.mkdir();write_json(d/'cases.json',item['cases']);write_json(d/'lime.json',{'row_ids':item['lime_row_ids'],'cases':item['lime']})
  np.savez_compressed(d/'shap.npz',**{k:np.asarray(v) for k,v in item['shap'].items()},row_ids=np.asarray(item['shap_row_ids']))
  with (d/'shap_importance.csv').open('x',newline='') as f:
   w=csv.writer(f);w.writerow(['feature','mean_absolute_shap']);v=item['shap']['values'][:500]
   for i,feat in enumerate(adapters[name].features):w.writerow([feat,float(np.abs(v[:,i]).mean())])
 timings['xai_serialization_seconds']=time.perf_counter()-stage;plot_start=time.perf_counter()
 import matplotlib
 matplotlib.use('Agg',force=True)
 import matplotlib.pyplot as plt
 for name,item in result['models'].items():
  d=out/name;v=item['shap']['values'][:500];fig,ax=plt.subplots();ax.barh(adapters[name].features,np.abs(v).mean(axis=0));ax.set_title(name+' | mean absolute SHAP');fig.tight_layout();fig.savefig(d/'shap_importance.png');plt.close(fig)
  for row_id in item['lime_row_ids']:
   index=item['shap_row_ids'].index(row_id);fig,ax=plt.subplots();ax.barh(adapters[name].features,item['shap']['values'][index]);ax.set_title(name+' | SHAP case '+str(row_id));fig.tight_layout();fig.savefig(d/('shap_'+str(row_id)+'.png'));plt.close(fig)
  for row_id,case in zip(item['lime_row_ids'],item['lime']):
   fig,ax=plt.subplots();pairs=case['contributions'];ax.barh([adapters[name].features[i] for i,_ in pairs],[v for _,v in pairs]);ax.set_title(name+' | LIME case '+str(row_id));fig.tight_layout();fig.savefig(d/('lime_'+str(row_id)+'.png'));plt.close(fig)
 timings['plot_generation_seconds']=time.perf_counter()-plot_start
 timings['xai_serialization_and_figures_seconds']=time.perf_counter()-stage
 write_json(out/'run_manifest.json',{'schema':'A5_V4_PRODUCTION_OUTPUT_5','subject':subject,'authorization_reference':authorization['reference'],'authorization_sha256':hashlib.sha256(json.dumps(authorization,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),'thresholds':thresholds,'aliases':{'FINAL':'B3','REDUCED':'A3-10','A2':'A1'},'scope':'SYNTHETIC_ONLY' if subject.get('scope')=='SYNTHETIC_ONLY' else 'FINAL','elapsed_before_verification_seconds':time.perf_counter()-start,'class_order':[0,1],'stage_timings':timings,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
 inv=inventory(out);(out/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in inv.items()))
 return out
