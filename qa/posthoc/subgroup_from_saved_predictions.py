#!/usr/bin/env python3
"""Descriptive post-hoc summaries only: no estimator load, fit, or predict."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
P=argparse.ArgumentParser(); P.add_argument('--csv',required=True,type=Path); P.add_argument('--evidence',type=Path,default=Path(__file__).resolve().parent/'evidence');P.add_argument('--output',required=True,type=Path); a=P.parse_args()
expected='19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0'
assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==expected,'Canonical CSV hash mismatch'
split=a.evidence/'shared_split_indices.npz';assert hashlib.sha256(split.read_bytes()).hexdigest()=='26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
pred=a.evidence/'exploratory_output/predictions.npz'; manifest=json.loads((a.evidence/'exploratory_output/run_manifest.json').read_text())
# verify original inventory entries before reading saved predictions
for line in (a.evidence/'exploratory_output/SHA256SUMS').read_text().splitlines():
 h,n=line.split(None,1)
 if n in ('predictions.npz','run_manifest.json'):
  assert hashlib.sha256((a.evidence/'exploratory_output'/n).read_bytes()).hexdigest()==h
with np.load(pred,allow_pickle=False) as p, np.load(split,allow_pickle=False) as s:
 idx=p['row_index'];y=p['y_true'].astype(int);assert np.array_equal(idx,s['test']) and len(idx)==38052 and len(np.unique(idx))==len(idx)
 df=pd.read_csv(a.csv,usecols=['Diabetes_binary','Sex','Age']); assert len(df)==253680
 sub=df.iloc[idx].reset_index(drop=True);assert np.array_equal(y,sub.Diabetes_binary.to_numpy())
 assert set(sub.Sex.unique())<=set([0,1]) and set(sub.Age.unique())<=set(range(1,14))
 rows=[]
 for model in ('FINAL','REDUCED'):
  score=p[model];t=manifest['thresholds'][model];predicted=score>=t
  for attr in ('Sex','Age'):
   for group in sorted(sub[attr].unique()):
    m=sub[attr].to_numpy()==group;yg=y[m];pg=predicted[m];sg=score[m]
    tp=int(((yg==1)&pg).sum());tn=int(((yg==0)&~pg).sum());fp=int(((yg==0)&pg).sum());fn=int(((yg==1)&~pg).sum())
    div=lambda x,d:x/d if d else None
    both=len(np.unique(yg))==2
    rows.append(dict(model=model,attribute=attr,group_code=int(group),n=int(m.sum()),n_positive=int(yg.sum()),threshold=t,prevalence=float(yg.mean()),AP=average_precision_score(yg,sg) if both else None,ROC_AUC=roc_auc_score(yg,sg) if both else None,precision=div(tp,tp+fp),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),F2=div(5*tp,5*tp+4*fn+fp),TN=tn,FP=fp,FN=fn,TP=tp,analysis_type='POST_HOC_DESCRIPTIVE_SAVED_PREDICTIONS'))
 a.output.parent.mkdir(parents=True,exist_ok=True)
 if a.output.exists():raise FileExistsError(a.output)
 pd.DataFrame(rows).to_csv(a.output,index=False)
 print('Saved:',a.output,'| No fit or inference; Age and Sex are dataset codes.')
 