"""Read-only independent verification; never loads registry or original dataset."""
import csv,hashlib,json,pathlib
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,matthews_corrcoef
from output_contract import inventory,sha
from case_selection import select_cases,lime_fidelity_warning

AP=[('B2_minus_B1','B2','B1'),('B3_minus_B1','B3','B1'),('A1_minus_B3','A1','B3'),('REDUCED_minus_A2','REDUCED','A2'),('FINAL_minus_B3','FINAL','B3')]
F2=[('F2_A1_minus_B3_at_reference_threshold','A1','B3',.5,.5),('F2_A2_minus_A1','A2','A1',.45545454545454545,.5),('F2_REDUCED_minus_A2','REDUCED','A2',.4307070707070707,.45545454545454545)]
KEYS={'B0','B1','B2','B3','A1','A2','A3-5','A3-10','A3-15','A3-21','FINAL','REDUCED'}
def check(x,msg):
 if not x:raise ValueError(msg)
def f2(y,p,t):
 q=p>=t;tp=np.count_nonzero((y==1)&q);fn=np.count_nonzero((y==1)&~q);fp=np.count_nonzero((y==0)&q);d=5*tp+4*fn+fp;return float(5*tp/d) if d else 0.
def independent_metrics(y,p,t):
 pred=p>=t;tn=int(np.count_nonzero((y==0)&~pred));fp=int(np.count_nonzero((y==0)&pred));fn=int(np.count_nonzero((y==1)&~pred));tp=int(np.count_nonzero((y==1)&pred))
 div=lambda a,b:a/b if b else 0.;rec=div(tp,tp+fn);spec=tn/(tn+fp) if tn+fp else float('nan')
 return {'average_precision':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else float('nan'),'accuracy':div(tp+tn,len(y)),'precision':div(tp,tp+fp),'recall':rec,'specificity':spec,'f1':div(2*tp,2*tp+fp+fn),'f2':div(5*tp,5*tp+4*fn+fp),'f1_macro':float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0)),'mcc':float(matthews_corrcoef(y,pred)),'balanced_accuracy':float(np.mean([rec,spec])) if tn+fp and tp+fn else (rec if tp+fn else spec),'tn':tn,'fp':fp,'fn':fn,'tp':tp,'threshold':float(t)}
def verify(root,subject,approval,expected_ids,expected_train_ids,expected_thresholds):
 root=pathlib.Path(root);inv={}
 for line in (root/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);p=pathlib.PurePosixPath(n);check(n not in inv and not p.is_absolute() and '..' not in p.parts and '\\' not in n,'bad inventory');inv[n]=h
 check(inv==inventory(root),'inventory mismatch')
 required={'predictions.npz','metrics.csv','reference_metrics.csv','bootstrap.csv','bootstrap_draws.npz','sampling.json','run_manifest.json'}
 for k in ('FINAL','REDUCED'):required.update({f'{k}/cases.json',f'{k}/lime.json',f'{k}/shap.npz',f'{k}/shap_importance.csv',f'{k}/shap_importance.png'})
 check(required.issubset(inv),'required output member missing')
 meta=json.loads((root/'run_manifest.json').read_text());check(meta['scope']==('SYNTHETIC_ONLY' if subject.get('scope')=='SYNTHETIC_ONLY' else 'FINAL') and meta['subject']==subject and meta['authorization_reference']==approval['reference'] and meta['authorization_sha256']==hashlib.sha256(json.dumps(approval,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest() and approval['subject']==subject and meta['class_order']==[0,1] and meta['aliases']=={'FINAL':'B3','REDUCED':'A3-10','A2':'A1'},'subject/alias binding')
 with np.load(root/'predictions.npz',allow_pickle=False) as z:
  check(set(z.files)==KEYS|{'row_index','y_true'},'prediction keys');ids=z['row_index'].copy();y=z['y_true'].copy();p={k:z[k].copy() for k in KEYS}
 check(np.array_equal(ids,expected_ids) and len(np.unique(ids))==len(ids) and y.shape==ids.shape and set(np.unique(y))=={0,1},'row identity or labels')
 for k,a in p.items():check(a.shape==ids.shape and np.isfinite(a).all() and ((a>=0)&(a<=1)).all(),'probabilities '+k)
 for a,b in [('A1','A2'),('FINAL','B3'),('REDUCED','A3-10')]:check(np.array_equal(p[a],p[b]),'alias mismatch')
 th=meta['thresholds'];check(th==expected_thresholds,'all frozen thresholds mismatch');fixed={'A1':.5,'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'A3-10':.4307070707070707,'REDUCED':.4307070707070707};check(all(th.get(k)==v for k,v in fixed.items()),'threshold mismatch')
 with (root/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
 check(len(rows)==len(KEYS) and set(r['model'] for r in rows)==KEYS,'metrics membership')
 for r in rows:
  ref=independent_metrics(y,p[r['model']],th[r['model']])
  for k,v in ref.items():check(np.isclose(float(r[k]),v,equal_nan=True,atol=1e-12,rtol=0),'metric mismatch '+k)
 with (root/'reference_metrics.csv').open() as f:reference_rows=list(csv.DictReader(f))
 check(len(reference_rows)==len(KEYS) and set(r['model'] for r in reference_rows)==KEYS,'reference metrics membership')
 for r in reference_rows:
  ref=independent_metrics(y,p[r['model']],.5)
  for field,v in ref.items():check(np.isclose(float(r[field]),v,equal_nan=True,atol=1e-12,rtol=0),'reference metric mismatch '+field)
 with np.load(root/'bootstrap_draws.npz',allow_pickle=False) as z:
  draws=z['indices'].copy();valid=z['valid'].copy();check(np.array_equal(z['row_index'],ids),'bootstrap row ids')
 expected=np.random.default_rng(42).integers(0,len(ids),size=(1000,len(ids)),dtype=np.int64);check(np.array_equal(draws,expected),'draw identities');mask=np.array([len(np.unique(y[d]))==2 for d in draws]);check(np.array_equal(valid,mask) and mask.any(),'bootstrap mask')
 with (root/'bootstrap.csv').open() as f:rows=list(csv.DictReader(f))
 check([r['comparison'] for r in rows]==[x[0] for x in AP+F2] and len(rows)==8,'contrasts')
 for row,spec in zip(rows,AP+F2):
  name,a,b=spec[:3];ta,tb=spec[3:] if len(spec)==5 else (None,None)
  check(row['metric']==('F2' if ta is not None else 'AP') and row['arm_a']==a and row['arm_b']==b and int(row['excluded'])==int((~mask).sum()),'contrast metadata mismatch')
  if ta is not None:check(float(row['threshold_a'])==ta and float(row['threshold_b'])==tb,'contrast threshold mismatch')
  def delta(ix):
   yy=y[ix]
   if ta is None:return float(average_precision_score(yy,p[a][ix])-average_precision_score(yy,p[b][ix]))
   return f2(yy,p[a][ix],ta)-f2(yy,p[b][ix],tb)
  point=delta(np.arange(len(ids)));lo,hi=np.percentile([delta(d) for d in draws[valid]],[2.5,97.5],method='linear')
  check(all(np.isclose(float(row[k]),v,atol=1e-12,rtol=0) for k,v in [('point',point),('ci_low',lo),('ci_high',hi)]) and int(row['attempted'])==1000 and int(row['valid'])==int(mask.sum()),'bootstrap mismatch '+name)
 sampling=json.loads((root/'sampling.json').read_text());g=np.asarray(sampling['global_row_ids']);bg=np.asarray(sampling['background_row_ids']);rng=np.random.default_rng(42);eg=np.sort(rng.choice(np.sort(ids),500,replace=False));eb=np.sort(rng.choice(np.sort(expected_train_ids),100,replace=False));check(np.array_equal(g,eg) and np.array_equal(bg,eb) and not set(bg)&set(ids),'sample identity')
 for k in ('FINAL','REDUCED'):
  cases=json.loads((root/k/'cases.json').read_text());check(cases==select_cases(ids,y,p[k],th[k]),'case selection');lime=json.loads((root/k/'lime.json').read_text());wanted=sorted({x['row_id'] for group in cases.values() for x in group['cases']});check(lime['row_ids']==wanted and len(lime['cases'])==len(wanted),'LIME cases');required.update({f'{k}/{method}_{i}.png' for i in wanted for method in ('lime','shap')})
  for row_id,v in zip(wanted,lime['cases']):
   check(np.isclose(v['original_probability'],p[k][np.flatnonzero(ids==row_id)[0]],atol=1e-7,rtol=0),'LIME original probability mismatch')
   score=v['weighted_r2'];check(v['prediction_rows']==5000 and v['prediction_calls']>0 and v['fidelity_warning']==lime_fidelity_warning(float('nan') if score is None else score) and len(v['contributions'])<=10,'LIME fidelity')
   check(all(isinstance(i,int) and 0<=i<(21 if k=='FINAL' else 10) and np.isfinite(w) for i,w in v['contributions']),'LIME contributions')
  with np.load(root/k/'shap.npz',allow_pickle=False) as z:
   rows=z['row_ids'];values=z['values'];bases=z['base_values'];pred=z['predictions'];res=z['residuals'];cols=21 if k=='FINAL' else 10
   check(values.shape==(len(rows),cols) and bases.shape==pred.shape==res.shape==(len(rows),) and np.array_equal(rows[:500],g) and set(wanted)<=set(rows) and np.isfinite(values).all() and np.all(z['effective_permutations']==4),'SHAP shape');check(np.allclose(pred,np.asarray([p[k][np.flatnonzero(ids==i)[0]] for i in rows]),atol=1e-7,rtol=0),'SHAP prediction mismatch');check(np.allclose(values.sum(axis=1)+bases-pred,0,atol=1e-5,rtol=0) and np.allclose(res,values.sum(axis=1)+bases-pred,atol=1e-12,rtol=0),'SHAP additivity')
 check(set(inv)==required,'unexpected output member')
 return {'status':'CONTENT_VERIFIED','inventory_sha256':sha(root/'SHA256SUMS')}
