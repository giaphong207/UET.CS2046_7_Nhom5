"""Amendment candidate: pure paired evaluation; no IO, model fitting or FINAL runner."""
import numpy as np
from sklearn.metrics import average_precision_score

AP_PAIRS = (('B2_minus_B1','B2','B1'),('B3_minus_B1','B3','B1'),('A1_minus_B3','A1','B3'),('REDUCED_minus_A2','REDUCED','A2'),('FINAL_minus_B3','FINAL','B3'))
F2_PAIRS = (('F2_A1_minus_B3_at_reference_threshold','A1','B3'),('F2_A2_minus_A1','A2','A1'),('F2_REDUCED_minus_A2','REDUCED','A2'))

def f2(y, p, threshold):
    pred = p >= threshold
    tp = np.sum((y == 1) & pred); fn = np.sum((y == 1) & ~pred); fp = np.sum((y == 0) & pred)
    denominator = 5*tp + 4*fn + fp
    return float(5*tp/denominator) if denominator else 0.0

def paired_bootstrap(y, probabilities, ids, thresholds, *, attempts=1000, seed=42):
    y=np.asarray(y); ids=np.asarray(ids)
    if y.ndim != 1 or not len(y) or ids.ndim != 1 or len(ids)!=len(y) or len(np.unique(ids))!=len(ids) or not np.isin(y,[0,1]).all() or len(np.unique(y))!=2: raise ValueError('invalid labels or row identities')
    if not isinstance(attempts,int) or attempts<1: raise ValueError('invalid attempts')
    arrays={}
    for _,a,b in AP_PAIRS:
        for key in (a,b):
            p=np.asarray(probabilities[key],dtype=float)
            if p.shape!=y.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('invalid probabilities: '+key)
            arrays[key]=p
    for _,a,b in F2_PAIRS:
        for key in (a,b):
            t=float(thresholds[key])
            if not np.isfinite(t) or not 0<=t<=1: raise ValueError('invalid threshold: '+key)
    if not np.array_equal(arrays['FINAL'],arrays['B3']): raise ValueError('FINAL/B3 probability identity mismatch')
    if thresholds['A1'] != .5: raise ValueError('A1 applied threshold must be 0.5')
    if not np.array_equal(arrays['A1'],arrays['A2']): raise ValueError('A1/A2 probability identity mismatch')
    rng=np.random.default_rng(seed); draws=rng.integers(0,len(y),size=(attempts,len(y)),dtype=np.int64)
    valid=np.array([len(np.unique(y[d]))==2 for d in draws])
    if not valid.any(): raise ValueError('no valid bootstrap draws')
    results=[]
    for metric,pairs in [('AP',AP_PAIRS),('F2',F2_PAIRS)]:
        for name,a,b in pairs:
            ta = .5 if metric=='F2' and name=='F2_A1_minus_B3_at_reference_threshold' else (float(thresholds[a]) if metric=='F2' else None)
            tb = .5 if metric=='F2' and name=='F2_A1_minus_B3_at_reference_threshold' else (float(thresholds[b]) if metric=='F2' else None)
            def diff(index):
                yy=y[index]; x=arrays[a][index]; z=arrays[b][index]
                if metric=='AP': return float(average_precision_score(yy,x)-average_precision_score(yy,z))
                return f2(yy,x,ta)-f2(yy,z,tb)
            delta=np.array([diff(d) for d in draws[valid]])
            lo,hi=np.percentile(delta,[2.5,97.5],method='linear')
            results.append(dict(metric=metric,comparison=name,arm_a=a,arm_b=b,point=diff(np.arange(len(y))),ci_low=float(lo),ci_high=float(hi),attempted=attempts,valid=int(valid.sum()),excluded=int((~valid).sum()),threshold_a=ta,threshold_b=tb,interpretation=('identity_sanity_check' if name=='FINAL_minus_B3' else ('joint_model_and_threshold_not_causal' if name=='F2_REDUCED_minus_A2' else 'contrast'))))
    return results,draws,valid
