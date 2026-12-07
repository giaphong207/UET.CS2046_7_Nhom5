"""Standalone antithetic Shapley permutation experiment; not SHAP-library parity."""
import json,time,pathlib
import numpy as np
rng=np.random.default_rng(741); bg=rng.normal(size=(32,10)); sample=rng.normal(size=(24,10))
def pred(x):
 z=.4*x[:,0]+.7*x[:,1]*x[:,2]-.5*x[:,3]*x[:,4]+.3*np.sin(x[:,5]*x[:,6])+.2*x[:,7]
 return 1/(1+np.exp(-z))
def run(budget,seed):
 rng=np.random.default_rng(seed);v=np.zeros_like(sample)
 for i,x in enumerate(sample):
  for _ in range(budget):
   order=rng.permutation(10)
   for order1 in (order,order[::-1]):
    masked=bg.copy();last=pred(masked).mean()
    for j in order1:
     masked[:,j]=x[j]; now=pred(masked).mean();v[i,j]+=now-last;last=now
 return v/(2*budget)
def ranks(x):
 result=np.empty(len(x));result[np.argsort(x)]=np.arange(len(x));return result
B=(1,4,16);S=(11,23,47);results={};records=[]
run(1,0)
for b in B:
 for seed in S:
  t=time.perf_counter();v=run(b,seed);elapsed=time.perf_counter()-t;results[b,seed]=v
  records.append({'permutations':b,'seed':seed,'seconds':elapsed,'max_abs_additivity_residual':float(np.abs(pred(bg).mean()+v.sum(axis=1)-pred(sample)).max())})
reference=np.mean([results[16,s] for s in S],axis=0);summary=[]
for b in B:
 vs=[results[b,s] for s in S];rs=[ranks(np.abs(v).mean(axis=0)) for v in vs]
 summary.append({'permutations':b,'mean_seconds':float(np.mean([r['seconds'] for r in records if r['permutations']==b])),'mean_attribution_rmse_vs_16_seed_mean':float(np.mean([np.sqrt(np.mean((v-reference)**2)) for v in vs])),'mean_pairwise_attribution_rmse':float(np.mean([np.sqrt(np.mean((vs[i]-vs[j])**2)) for i in range(3) for j in range(i+1,3)])),'mean_pairwise_global_importance_spearman':float(np.mean([np.corrcoef(rs[i],rs[j])[0,1] for i in range(3) for j in range(i+1,3)]))})
out=pathlib.Path(__file__).parent/'local_permutation_benchmark_results.json';out.write_text(json.dumps({'scope':'local synthetic antithetic permutation Shapley; independent implementation, not SHAP library parity','features':10,'background_rows':32,'sample_rows':24,'seeds':S,'reference':'mean of three 16-permutation estimates, not ground truth','records':records,'summaries':summary},indent=2,allow_nan=False)+'\n');print(out.read_text())
