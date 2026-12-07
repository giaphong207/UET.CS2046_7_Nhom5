"""Independent synthetic evaluation primitives. No data loading, fitting, or release."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, matthews_corrcoef

PAIRS = [('B2_minus_B1','B2','B1'),('B3_minus_B1','B3','B1'),('A1_minus_B3','A1','B3'),('REDUCED_minus_A2','REDUCED','A2'),('FINAL_minus_B3','FINAL','B3')]

def validate(y,p,ids):
    y=np.asarray(y); p=np.asarray(p); ids=np.asarray(ids)
    if y.ndim != 1 or p.ndim != 1 or ids.ndim != 1 or not len(y) or len(y)!=len(p) or len(y)!=len(ids): raise ValueError('row alignment')
    if len(np.unique(ids))!=len(ids): raise ValueError('duplicate IDs')
    if not np.isin(y,[0,1]).all(): raise ValueError('invalid labels')
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('invalid probabilities')
    return y.astype(int),p.astype(float)

def metrics(y,p,ids,threshold):
    y,p=validate(y,p,ids)
    if not np.isfinite(threshold) or not 0<=threshold<=1: raise ValueError('invalid threshold')
    pred=p>=threshold
    tn=int(((y==0)&~pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum());tp=int(((y==1)&pred).sum())
    div=lambda a,b: a/b if b else 0.0
    rec=div(tp,tp+fn); spec=tn/(tn+fp) if tn+fp else float('nan')
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else float('nan'),accuracy=div(tp+tn,len(y)),precision=div(tp,tp+fp),recall=rec,specificity=spec,f1=div(2*tp,2*tp+fp+fn),f2=div(5*tp,5*tp+4*fn+fp),f1_macro=float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0)),mcc=float(matthews_corrcoef(y,pred)),balanced_accuracy=float(np.mean([rec,spec])) if tn+fp and tp+fn else (rec if tp+fn else spec),tn=tn,fp=fp,fn=fn,tp=tp,threshold=float(threshold))

def paired_bootstrap(y,probabilities,ids,attempts=1000,seed=42):
    ids=np.asarray(ids); y=np.asarray(y)
    for _,a,b in PAIRS:
        for k in (a,b): validate(y,probabilities[k],ids)
    rng=np.random.default_rng(seed); draws=rng.integers(0,len(y),size=(attempts,len(y)),dtype=np.int64)
    valid=np.array([len(np.unique(y[d]))==2 for d in draws]); results=[]
    if not valid.any(): raise ValueError('no valid bootstrap draws')
    for name,a,b in PAIRS:
        x=np.asarray(probabilities[a]);z=np.asarray(probabilities[b]); identical=np.array_equal(x,z)
        point=0.0 if identical else float(average_precision_score(y,x)-average_precision_score(y,z))
        delta=np.zeros(valid.sum()) if identical else np.array([average_precision_score(y[d],x[d])-average_precision_score(y[d],z[d]) for d in draws[valid]])
        lo,hi=np.percentile(delta,[2.5,97.5],method='linear')
        results.append(dict(comparison=name,point=point,ci_low=float(lo),ci_high=float(hi),attempted=attempts,valid=int(valid.sum()),excluded=int((~valid).sum())))
    return results,draws,valid
