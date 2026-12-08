"""Pure ranking and stability computations; 16 is a reference, not truth."""
import itertools
import numpy as np

def ranking(values, features):
    v=np.asarray(values,dtype=float)
    if v.ndim!=1 or len(v)!=len(features) or len(set(features))!=len(features) or not np.isfinite(v).all(): raise ValueError('invalid importance')
    return [features[i] for i in sorted(range(len(features)),key=lambda i:(-v[i],i))]

def importance(values):
    a=np.asarray(values,dtype=float)
    if a.ndim!=2 or not np.isfinite(a).all(): raise ValueError('invalid attribution matrix')
    return np.mean(np.abs(a),axis=0)

def rmse(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('invalid arrays')
    return float(np.sqrt(np.mean((a-b)**2)))

def spearman(a,b):
    # Rank ties receive their average rank, independently of feature-order tie-break.
    def ranks(v):
        v=np.asarray(v); order=np.argsort(v,kind='stable'); r=np.empty(len(v),dtype=float);i=0
        while i<len(v):
            j=i+1
            while j<len(v) and v[order[j]]==v[order[i]]:j+=1
            r[order[i:j]]=(i+j-1)/2;i=j
        return r
    x=ranks(a);y=ranks(b)
    if np.std(x)==0 or np.std(y)==0:return None
    return float(np.corrcoef(x,y)[0,1])

def summary(arrays, features, budgets=(1,4,16), seeds=(11,23,47)):
    ref=np.mean([arrays[(16,s)] for s in seeds],axis=0);rows=[];agg={}
    for b in budgets:
        imp=[importance(arrays[(b,s)]) for s in seeds];agg[b]=np.mean(imp,axis=0)
        for s in seeds:
            v=arrays[(b,s)];iv=importance(v);rank=ranking(iv,features);rr=ranking(importance(ref),features)
            rows.append({'budget':b,'seed':s,'importance':iv.tolist(),'ranking':rank,'rmse_vs_reference':rmse(v,ref),'spearman_vs_reference':spearman(iv,importance(ref)),'top5_overlap_vs_reference':len(set(rank[:5])&set(rr[:5])),'top10_overlap_vs_reference':len(set(rank[:10])&set(rr[:10])),'top10_order_vs_reference':rank[:10]==rr[:10]})
    pairs=[]
    for b in budgets:
        for s,t in itertools.combinations(seeds,2):
            x=arrays[(b,s)];y=arrays[(b,t)];ix=importance(x);iy=importance(y);rx=ranking(ix,features);ry=ranking(iy,features)
            pairs.append({'budget':b,'seeds':[s,t],'rmse':rmse(x,y),'spearman':spearman(ix,iy),'top5_overlap':len(set(rx[:5])&set(ry[:5])),'top10_overlap':len(set(rx[:10])&set(ry[:10])),'top10_order_equal':rx[:10]==ry[:10]})
    r4=ranking(agg[4],features);r16=ranking(agg[16],features)
    return {'per_run':rows,'pairwise_seeds':pairs,'aggregate_importance':{str(k):v.tolist() for k,v in agg.items()},'aggregate_rankings':{str(k):ranking(v,features) for k,v in agg.items()},'top5_set_equal_4_vs_16':set(r4[:5])==set(r16[:5]),'ordered_top10_equal_4_vs_16':r4[:10]==r16[:10],'reference':'16 seed-mean attribution, not ground truth','capacity_decision':'CAPACITY_DECISION_PENDING','selection_decision':'SELECTION_RULE_PENDING'}
