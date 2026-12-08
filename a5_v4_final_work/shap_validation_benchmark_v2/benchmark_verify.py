"""Independent evidence verifier and finalizer; no predictive models or labels."""
import argparse,csv,hashlib,json,pathlib
import numpy as np
from benchmark_transport import approval_check,filehash,read_zip
EXPECTED_SPLIT_SHA="26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"

def need(ok,msg):
 if not ok:raise ValueError(msg)
def rank(v,features):return [features[i] for i in sorted(range(len(features)),key=lambda i:(-float(v[i]),i))]
def rms(a,b):return float(np.sqrt(np.mean((a-b)**2)))
def corr(x,y):
 def ranks(a):
  return np.array([sum(v<u for v in a)+(sum(v==u for v in a)-1)/2 for u in a],float)
 a=ranks(x);b=ranks(y)
 return None if not a.std() or not b.std() else float(np.corrcoef(a,b)[0,1])
def near(x,y):return (x is None and y is None) or (x is not None and y is not None and np.isclose(x,y,rtol=1e-10,atol=1e-12))
def verify_content(root,expected_source_sha256):
 root=pathlib.Path(root);run=json.loads((root/'run_identity.json').read_text());models=run['models']
 proto,approval=approval_check(root/'benchmark_protocol.json',root/'benchmark_approval.json',models=models)
 need(filehash(root/'benchmark_source.zip')==expected_source_sha256,'source ZIP does not match independently supplied digest')
 source=read_zip((root/'benchmark_source.zip').read_bytes());manifest=json.loads(source.pop('qa_manifest.json'));need(manifest['files']==run['source_files'] and set(source)==set(manifest['files']) and all(hashlib.sha256(source[n]).hexdigest()==h for n,h in manifest['files'].items()),'source identity mismatch')
 for n in ('benchmark_decision.json','resource_diagnostics.json','benchmark_run.log','runtime_config.json','evidence/setup.json','evidence/environment_replay.json','evidence/dependency_import_diagnostic.json'):
  need((root/n).is_file(),'missing runtime evidence: '+n)
 need(filehash(root/'benchmark_protocol.json')==run['protocol_sha256'] and filehash(root/'benchmark_approval.json')==run['approval_sha256'],'subject hash mismatch')
 need(filehash(root/'canonical_split.npz')==EXPECTED_SPLIT_SHA,'split identity mismatch')
 with np.load(root/'canonical_split.npz',allow_pickle=False) as sp:
  train=np.sort(sp['train']);val=np.sort(sp['validation']);test=sp['test']
  need(not np.intersect1d(train,val).size and not np.intersect1d(train,test).size and not np.intersect1d(val,test).size,'partition overlap')
  rng=np.random.default_rng(proto['sampling_seed']);expected_ev=np.sort(rng.choice(val,proto['evaluation_rows'],replace=False));expected_bg=np.sort(rng.choice(train,proto['background_rows'],replace=False))
 need(models==['B3','A3-10'] and proto['expected_configurations']==18,'two-model scope required')
 resource=json.loads((root/'resource_diagnostics.json').read_text())
 need(all(k in resource for k in ('memory_available_proc_meminfo','cgroup_memory_raw','storage_free_bytes','benchmark_output_bytes_before_resource_and_inventory','provider_time_limit_seconds','provider_memory_limit_bytes','provider_output_quota_bytes')),'incomplete resource diagnostics')
 all_summaries={};cross_ids=None
 for model in models:
  arrays={};meta={};features=None;ev0=bg0=None
  for b in proto['budgets']:
   for seed in proto['seeds']:
    d=root/model/('%02d_%02d'%(b,seed));m=json.loads((d/'metadata.json').read_text());meta[b,seed]=m
    need((m['model'],m['budget'],m['seed'])==(model,b,seed),'configuration mismatch')
    need(m['identity']['archive_sha256']=='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d' and m['identity']['registry_sha256']=='d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb','registry identity mismatch')
    need(m['shap_version']=='0.54.1' and m['measured_seconds']>0 and m['warmup_seconds']>=0 and m['peak_rss_bytes']>0,'invalid runtime diagnostics')
    with np.load(d/'arrays.npz',allow_pickle=False) as a:
     f=a['features'].tolist();x=a['values'];ev=a['evaluation_ids'];bg=a['background_ids'];pred=a['predictions'];base=a['base_values'];res=a['residuals'];vary=a['varying_features'];mx=a['max_evals'];effective=a['effective_permutations']
     need(len(f)==(21 if model=='B3' else 10) and len(set(f))==len(f) and x.shape==(20,len(f)) and np.isfinite(x).all(),'attribution shape/values')
     need(ev.shape==(20,) and bg.shape==(100,) and len(set(ev.tolist()))==20 and len(set(bg.tolist()))==100 and not np.intersect1d(ev,bg).size,'sample identity')
     need(np.array_equal(ev,expected_ev) and np.array_equal(bg,expected_bg),'sample selection mismatch')
     if features is not None:need(features==f and np.array_equal(ev0,ev) and np.array_equal(bg0,bg),'inconsistent sample/features')
     if cross_ids is not None:need(np.array_equal(ev,cross_ids[0]) and np.array_equal(bg,cross_ids[1]),'cross-model IDs differ')
     else:cross_ids=(ev.copy(),bg.copy())
     features=f;ev0=ev.copy();bg0=bg.copy();arrays[b,seed]=x.copy()
     need(pred.shape==(20,) and base.shape==(20,) and res.shape==(20,) and np.isfinite(pred).all() and np.all((pred>=0)&(pred<=1)) and np.isfinite(base).all(),'prediction shape')
     need(np.allclose(res,base+x.sum(axis=1)-pred,rtol=0,atol=1e-12) and np.all(np.abs(res)<=proto['additivity_atol']),'additivity')
     need(vary.shape==(20,) and np.all((vary>0)&(vary<=len(f))) and np.array_equal(mx,b*(2*vary+1)) and np.all(effective==b),'budget semantics')
  with (root/model/'feature_rankings.csv').open(newline='') as f:table=list(csv.DictReader(f))
  need(len(table)==9*len(features),'ranking table size')
  s=json.loads((root/model/'summary.json').read_text());need(len(s['per_run'])==9 and len(s['pairwise_seeds'])==9,'summary count');ref=np.mean([arrays[16,t] for t in proto['seeds']],axis=0);refimp=np.abs(ref).mean(axis=0);refrank=rank(refimp,features)
  for b in proto['budgets']:
   imp=np.mean([np.abs(arrays[b,t]).mean(axis=0) for t in proto['seeds']],axis=0)
   need(np.allclose(imp,s['aggregate_importance'][str(b)],rtol=1e-10,atol=1e-12) and rank(imp,features)==s['aggregate_rankings'][str(b)],'aggregate ranking')
   for seed in proto['seeds']:
    x=arrays[b,seed];iv=np.abs(x).mean(axis=0);r=rank(iv,features)
    matches=[v for v in s['per_run'] if v['budget']==b and v['seed']==seed];need(len(matches)==1,'run summary count');v=matches[0]
    rows=[q for q in table if int(q['budget'])==b and int(q['seed'])==seed];need(len(rows)==len(features) and all(int(q['rank'])==i+1 and q['feature']==r[i] and near(float(q['mean_abs_shap']),iv[features.index(r[i])]) for i,q in enumerate(rows)),'ranking table mismatch')
    need(np.allclose(iv,v['importance'],rtol=1e-10,atol=1e-12) and v['ranking']==r and near(v['rmse_vs_reference'],rms(x,ref)) and near(v['spearman_vs_reference'],corr(iv,refimp)) and v['top5_overlap_vs_reference']==len(set(r[:5])&set(refrank[:5])) and v['top10_overlap_vs_reference']==len(set(r[:10])&set(refrank[:10])) and v['top10_order_vs_reference']==(r[:10]==refrank[:10]),'run statistics mismatch')
   for i,seed in enumerate(proto['seeds']):
    for other in proto['seeds'][i+1:]:
     x=arrays[b,seed];y=arrays[b,other];ix=np.abs(x).mean(axis=0);iy=np.abs(y).mean(axis=0);rx=rank(ix,features);ry=rank(iy,features)
     matches=[v for v in s['pairwise_seeds'] if v['budget']==b and v['seeds']==[seed,other]];need(len(matches)==1,'pairwise summary count');v=matches[0]
     need(near(v['rmse'],rms(x,y)) and near(v['spearman'],corr(ix,iy)) and v['top5_overlap']==len(set(rx[:5])&set(ry[:5])) and v['top10_overlap']==len(set(rx[:10])&set(ry[:10])) and v['top10_order_equal']==(rx[:10]==ry[:10]),'pairwise statistics mismatch')
  r4=s['aggregate_rankings']['4'];r16=s['aggregate_rankings']['16']
  need(s['top5_set_equal_4_vs_16']==(set(r4[:5])==set(r16[:5])) and s['ordered_top10_equal_4_vs_16']==(r4[:10]==r16[:10]),'selection comparison')
  need(s['selection_decision']=='HUMAN_REVIEW_REQUIRED','automatic selection prohibited')
  need(s['capacity_decision']=='CAPACITY_DECISION_PENDING','SHAP alone cannot establish production capacity')
  all_summaries[model]=s
  for b in proto['budgets']:
   estimate=s['capacity_estimates'][str(b)];seconds=max(m['measured_seconds'] for (bb,_),m in meta.items() if bb==b)
   need(near(estimate['rows_per_second_min'],min(20/m['measured_seconds'] for (bb,_),m in meta.items() if bb==b)),'throughput mismatch')
   need(near(estimate['prediction_rows_per_second_min'],min(m['prediction_rows']/m['measured_seconds'] for (bb,_),m in meta.items() if bb==b)),'prediction throughput mismatch')
   need(estimate['peak_worker_rss_bytes']==max(m['peak_rss_bytes'] for (bb,_),m in meta.items() if bb==b),'capacity RSS mismatch')
   for k in proto['local_case_scenarios']:need(near(estimate['seconds_for_500_plus_local_cases'][str(k)],seconds*(500+k)/20),'capacity calculation mismatch')
 decision=json.loads((root/'benchmark_decision.json').read_text())
 expected=all(q['top5_set_equal_4_vs_16'] and q['ordered_top10_equal_4_vs_16'] for q in all_summaries.values())
 need(decision['models']==models and decision['strict_stability_pass_both']==expected and decision['capacity_decision']=='CAPACITY_DECISION_PENDING' and decision['selection_decision']=='HUMAN_REVIEW_REQUIRED' and decision['reserve_fraction']==0.2 and decision['lime_perturbations_up_to_total']==80000 and decision['lime_runtime']=='UNMEASURED','combined decision mismatch')
 for m in models:
  need(decision['per_model'][m]=={k:all_summaries[m][k] for k in ('top5_set_equal_4_vs_16','ordered_top10_equal_4_vs_16')},'per-model decision mismatch')
 for b in proto['budgets']:
  need(near(decision['shap_seconds_500_plus_8_two_models'][str(b)],sum(all_summaries[m]['capacity_estimates'][str(b)]['seconds_for_500_plus_local_cases']['8'] for m in models)),'combined workload mismatch')
 return {'status':'CONTENT_VERIFIED','models':models,'configurations':18}

def inventory(root):
 root=pathlib.Path(root);files=list(root.rglob('*'))
 if any(p.is_symlink() for p in files):raise ValueError('symlink forbidden')
 return {p.relative_to(root).as_posix():filehash(p) for p in sorted(files) if p.is_file() and p.relative_to(root).as_posix() not in ('SHA256SUMS','COMPLETE.json')}
def finalize(root,expected_source_sha256):
 root=pathlib.Path(root);result=verify_content(root,expected_source_sha256)
 for n in ('SHA256SUMS','COMPLETE.json'):
  if (root/n).exists():raise FileExistsError(n)
 inv=inventory(root);(root/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in inv.items()))
 (root/'COMPLETE.json').write_text(json.dumps({'status':'COMPLETE','inventory_sha256':filehash(root/'SHA256SUMS'),'content_verification':result},indent=2)+'\n')
def verify(root,expected_source_sha256):
 root=pathlib.Path(root);complete=json.loads((root/'COMPLETE.json').read_text());need(complete['status']=='COMPLETE' and complete['inventory_sha256']==filehash(root/'SHA256SUMS'),'completion mismatch')
 rows=(root/'SHA256SUMS').read_text().splitlines();inv={}
 for line in rows:
  h,n=line.split('  ',1);need(n not in inv and len(h)==64,'invalid inventory');inv[n]=h
 need(inv==inventory(root),'inventory mismatch');return verify_content(root,expected_source_sha256)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--finalize',action='store_true');p.add_argument('--source-sha256',required=True);a=p.parse_args()
 if a.finalize:finalize(a.output,a.source_sha256)
 print(json.dumps(verify(a.output,a.source_sha256),indent=2))
